# Sourced by CELLECT's Bash launchers. Keep the job's PID and exit status intact.
cellect_start_log() {
  local prefix=$1 project=${2:-/home/czh23/CELLECT} log_file
  case "${AUTO_LOG:-1}" in
    0|off|false) return 0 ;;
    1|on|true) ;;
    *) echo 'AUTO_LOG must be 1/0, on/off, or true/false' >&2; return 2 ;;
  esac
  prefix=${prefix//[^[:alnum:]_.-]/_}
  log_file=${LOG_FILE:-${LOG_DIR:-$project/output/debug_logs}/${prefix}_$(date +%Y%m%d_%H%M%S)_$$.log}
  mkdir -p -- "$(dirname -- "$log_file")"
  : >>"$log_file"
  exec > >(tee --output-error=warn -a -- "$log_file") 2>&1
  printf '[CELLECT] console log: %s\n' "$log_file"
}
