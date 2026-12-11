from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F

from .build import SamPerBandImageEncoder, _load_state_dict, build_per_band_sam_encoder
from .decoder import SamCellectDecoder
from .mask_decoder import MaskDecoder
from .mask_memory import recompute_mask_blocks
from .prompt_encoder import PromptEncoder
from .transformer import TwoWayTransformer


class SamCellect2D(nn.Module):
    """SAM image encoder with dense confidence/shape proposal decoder."""

    def __init__(
        self,
        encoder: SamPerBandImageEncoder,
        decoder: SamCellectDecoder,
        *,
        image_size: int = 512,
        patch_size: int = 16,
        candidate_count: int = 5,
        shape_feature_dim: int = 6,
        enable_matchers: bool = False,
        dynamic_image_size: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.dynamic_image_size = bool(dynamic_image_size)
        self.supports_processing_ids = True
        image_embedding_size = self.image_size // self.patch_size
        self.prompt_encoder = PromptEncoder(
            embed_dim=256,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(self.image_size, self.image_size),
            mask_in_chans=16,
        )
        self.mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=256,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=256,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        )

    def forward(
        self,
        x: Tensor,
        *,
        zscale_cache: Optional[Tensor] = None,
        input_is_preprocessed: bool = False,
        processing_ids: Optional[Tensor] = None,
        psf_stamps: Optional[Tensor] = None,
        psf_native_sizes: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        encoded = self.encoder(
            x,
            zscale_cache=zscale_cache,
            input_is_preprocessed=input_is_preprocessed,
            return_input=True,
            psf_stamps=psf_stamps,
        )
        features = encoded["features"]
        images = encoded["preprocessed_images"]
        decoder_kwargs = {}
        prompt_ir = getattr(self.decoder, 'prompt_ir', None)
        if prompt_ir is not None and prompt_ir.image_pyramid is not None:
            # The encoder sanitizes its input. Preserve known invalid support
            # for image-condition pooling before nan_to_num loses that mask.
            valid = torch.isfinite(x)
            if x.ndim == 5:
                valid = valid.all(dim=2)
            decoder_kwargs['image_valid_mask'] = valid
        outputs = self.decoder(
            features,
            images=images,
            output_size=tuple(x.shape[-2:]),
            processing_ids=processing_ids,
            psf_stamps=psf_stamps,
            psf_native_sizes=psf_native_sizes,
            **decoder_kwargs,
        )
        outputs["image_embeddings"] = features
        if "style_logit" in encoded:
            outputs["style_logit"] = encoded["style_logit"]
            outputs["style_alpha"] = encoded["style_alpha"]
        return outputs

    def forward_sam_masks(
        self,
        image_embeddings: Tensor,
        prompt_batch_indices: Tensor,
        point_coords: Tensor,
        boxes: Optional[Tensor],
        *,
        multimask_output: bool = True,
        chunk_size: int = 128,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Run SAM mask decoder for many prompts grouped by source image.

        ``image_embeddings`` may be [B, band, 256, h, w] or [B*band, 256, h, w].
        Prompt coordinates and boxes are in the unpadded input image frame.
        ``boxes`` may be ``None`` for center-only prompting. When ``output_size``
        is supplied, low-resolution logits are first resized to the padded image
        size and then cropped to that unpadded output size.
        """

        if prompt_batch_indices.numel() == 0:
            mask_height = int(image_embeddings.shape[-2]) * 4
            mask_width = int(image_embeddings.shape[-1]) * 4
            if output_size is not None:
                mask_height, mask_width = (int(v) for v in output_size)
            empty_masks = image_embeddings.new_zeros(
                (0, 3 if multimask_output else 1, mask_height, mask_width)
            )
            empty_iou = image_embeddings.new_zeros((0, 3 if multimask_output else 1))
            return empty_masks, empty_iou
        if image_embeddings.ndim == 5:
            flat_embeddings = image_embeddings.reshape(
                image_embeddings.shape[0] * image_embeddings.shape[1],
                *image_embeddings.shape[2:],
            )
        elif image_embeddings.ndim == 4:
            flat_embeddings = image_embeddings
        else:
            raise ValueError(f"image_embeddings must be 4D or 5D, got {tuple(image_embeddings.shape)}")

        prompt_batch_indices = prompt_batch_indices.to(device=flat_embeddings.device, dtype=torch.long)
        point_coords = point_coords.to(device=flat_embeddings.device, dtype=flat_embeddings.dtype)
        if boxes is not None:
            boxes = boxes.to(device=flat_embeddings.device, dtype=flat_embeddings.dtype)
        mask_chunks: list[Tensor] = []
        iou_chunks: list[Tensor] = []
        embedding_size = (int(flat_embeddings.shape[-2]), int(flat_embeddings.shape[-1]))
        padded_image_size = (
            embedding_size[0] * self.patch_size,
            embedding_size[1] * self.patch_size,
        )
        if output_size is not None:
            output_size = (int(output_size[0]), int(output_size[1]))
            if output_size[0] > padded_image_size[0] or output_size[1] > padded_image_size[1]:
                raise ValueError(
                    f"requested SAM mask output size {output_size} exceeds padded image size {padded_image_size}"
                )
        dense_pe = self.prompt_encoder.get_dense_pe(embedding_size).to(
            device=flat_embeddings.device,
            dtype=flat_embeddings.dtype,
        )

        def decode(batch_chunk, coords, chunk_boxes):
            coords = coords.unsqueeze(1)
            labels = torch.ones((coords.shape[0], 1), device=coords.device, dtype=torch.int64)
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=(coords, labels),
                boxes=chunk_boxes,
                masks=None,
                image_embedding_size=embedding_size,
                input_image_size=padded_image_size,
            )
            image_embedding = flat_embeddings[batch_chunk]
            image_pe = dense_pe.expand(image_embedding.shape[0], -1, -1, -1)
            low_res_masks, iou_predictions = self.mask_decoder(
                image_embeddings=image_embedding,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
            )
            if output_size is not None:
                low_res_masks = F.interpolate(
                    low_res_masks,
                    size=padded_image_size,
                    mode="bilinear",
                    align_corners=False,
                )
                low_res_masks = low_res_masks[..., : output_size[0], : output_size[1]]
            return low_res_masks, iou_predictions

        total = int(prompt_batch_indices.numel())
        # Dense fields otherwise keep every decoder block's activations alive
        # until the detection and mask branches reach their shared backward.
        # Budget 64 bytes of decoder activations per prompt/embedding element.
        # Small workloads on a roomy GPU can do a single forward pass.
        recompute = (self.training and torch.is_grad_enabled() and total > chunk_size
                     and recompute_mask_blocks(flat_embeddings, total * flat_embeddings[0].numel() * 64, 12 << 30))
        for start in range(0, total, int(chunk_size)):
            pos = slice(start, start + int(chunk_size))
            args = (prompt_batch_indices[pos], point_coords[pos], None if boxes is None else boxes[pos])
            # Keep the final block for backward; its activations fit the normal
            # single-block path and need no second forward pass.
            if recompute and start + chunk_size < total:
                low_res_masks, iou_predictions = checkpoint(decode, *args, use_reentrant=False)
            else:
                low_res_masks, iou_predictions = decode(*args)
            mask_chunks.append(low_res_masks)
            iou_chunks.append(iou_predictions)
        return torch.cat(mask_chunks, dim=0), torch.cat(iou_chunks, dim=0)


def _initialize_scratch_vit(encoder: nn.Module) -> None:
    """Initialize each ViT patch as a linear projection and each attention/MLP projection with Xavier."""
    projection = encoder.patch_embed.proj
    nn.init.xavier_uniform_(projection.weight.flatten(1))
    nn.init.zeros_(projection.bias)
    for module in encoder.blocks.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def build_sam_cellect2d(
    model_type: str = "vit_b",
    *,
    checkpoint: Optional[str | Path] = None,
    random_init: bool = False,
    num_bands: int = 5,
    image_size: int = 512,
    patch_size: int = 16,
    seg_classes: int = 2,
    confidence_levels: int = 5,
    embedding_dim: int = 64,
    shape_channels: int = 3,
    decoder_channels: Sequence[int] = (256, 128, 64, 32),
    use_cen: bool = True,
    cen_input_image: bool = True,
    cen_width: int = 8,
    decoder_denoised_film: bool = False,
    encoder_style_prompt: bool = False,
    style_prompt_dim: int = 32,
    style_prompt_layers: Sequence[int] = (2, 5, 8),
    style_adapter_dim: int = 32,
    style_router_temperature: float = 1.0,
    psf_encoder_injection: str = "none",
    psf_hidden_dim: int = 32,
    psf_num_heads: int = 8,
    psf_decoder_stages: Sequence[str] = (),
    psf_depthwise_min_kernel_size: int = 3,
    psf_depthwise_max_kernel_size: Optional[int] = None,
    decoder_prompt_ir: bool = False,
    prompt_ir_stages: Sequence[str] = ('stem','up1','up2'),
    prompt_ir_config: Optional[dict] = None,
    candidate_count: int = 5,
    shape_feature_dim: int = 6,
    enable_matchers: bool = False,
    strict: bool = False,
    astro_preprocess_in_model: bool = True,
    astro_preprocess_clip_sigma: float = 3.0,
    astro_preprocess_sigma_iters: int = -1,
    astro_preprocess_z_clip: Optional[Tuple[float, float]] = None,
    dynamic_image_size: bool = False,
    proposal_mode: str = 'ordinal',
    heatmap_image_fusion: bool = False,
) -> SamCellect2D:
    if random_init and checkpoint is not None:
        raise ValueError("Random initialization cannot load a SAM checkpoint")
    psf_encoder_injection = str(psf_encoder_injection)
    if psf_encoder_injection not in {"none", "pre_neck", "post_neck", "both"}:
        raise ValueError(
            "psf_encoder_injection must be one of 'none', 'pre_neck', 'post_neck', or 'both', "
            f"got {psf_encoder_injection!r}"
        )
    loaded_checkpoint = _load_state_dict(checkpoint) if checkpoint is not None else None
    encoder = build_per_band_sam_encoder(
        model_type,
        checkpoint=loaded_checkpoint,
        num_bands=num_bands,
        image_size=image_size,
        patch_size=patch_size,
        strict=strict,
        astro_preprocess_in_model=astro_preprocess_in_model,
        astro_preprocess_clip_sigma=astro_preprocess_clip_sigma,
        astro_preprocess_sigma_iters=astro_preprocess_sigma_iters,
        astro_preprocess_z_clip=astro_preprocess_z_clip,
        style_prompt_enabled=encoder_style_prompt,
        style_prompt_dim=style_prompt_dim,
        style_prompt_layers=style_prompt_layers,
        style_adapter_dim=style_adapter_dim,
        style_router_temperature=style_router_temperature,
        dynamic_image_size=dynamic_image_size,
        psf_pre_neck=psf_encoder_injection in {"pre_neck", "both"},
        psf_post_neck=psf_encoder_injection in {"post_neck", "both"},
        psf_hidden_dim=int(psf_hidden_dim),
        psf_num_heads=int(psf_num_heads),
    )
    decoder = SamCellectDecoder(
        proposal_mode=proposal_mode,
        heatmap_image_fusion=heatmap_image_fusion,
        in_channels=256,
        seg_classes=seg_classes,
        confidence_levels=confidence_levels,
        embedding_dim=embedding_dim,
        shape_channels=shape_channels,
        decoder_channels=decoder_channels,
        use_cen=use_cen,
        cen_input_image=cen_input_image,
        cen_width=cen_width,
        use_denoised_film=decoder_denoised_film,
        psf_depthwise_stages=tuple(psf_decoder_stages),
        psf_depthwise_min_kernel_size=int(psf_depthwise_min_kernel_size),
        psf_depthwise_max_kernel_size=psf_depthwise_max_kernel_size,
        use_prompt_ir=decoder_prompt_ir,
        prompt_ir_stages=prompt_ir_stages,
        prompt_ir_config=prompt_ir_config,
    )
    model = SamCellect2D(
        encoder,
        decoder,
        image_size=image_size,
        patch_size=patch_size,
        candidate_count=candidate_count,
        shape_feature_dim=shape_feature_dim,
        enable_matchers=enable_matchers,
        dynamic_image_size=dynamic_image_size,
    )
    if random_init:
        # Initialize last so the proposal and mask heads share their ordinary
        # seeded construction order with checkpoint-initialized experiments.
        _initialize_scratch_vit(encoder.image_encoder)
    if loaded_checkpoint is not None:
        load_sam_prompt_mask_checkpoint(model, loaded_checkpoint)
    return model


def load_sam_prompt_mask_checkpoint(
    model: SamCellect2D,
    checkpoint: str | Path | Mapping[str, Tensor],
) -> None:
    state = _load_state_dict(checkpoint)
    prompt_state = {
        key.removeprefix("prompt_encoder."): value
        for key, value in state.items()
        if str(key).startswith("prompt_encoder.")
    }
    mask_state = {
        key.removeprefix("mask_decoder."): value
        for key, value in state.items()
        if str(key).startswith("mask_decoder.")
    }
    if prompt_state:
        model.prompt_encoder.load_state_dict(prompt_state, strict=True)
    if mask_state:
        model.mask_decoder.load_state_dict(mask_state, strict=True)
