cd "$(dirname "${BASH_SOURCE[0]}")"
root="$HOME/fix_paper_ply"
export PYTHONPATH="$PWD:$root/cugmine_region_contour_20261207/src/vendor/dinov2:$root/workspace/cug_new5/cug_3090_5models/sources/VSSD"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONUNBUFFERED=1
python_for() {
    case "$1" in
        E1|E2) echo "$HOME/miniconda3/envs/cug_vssd/bin/python";;
        *) echo "$HOME/miniconda3/envs/cugmine/bin/python";;
    esac
}
