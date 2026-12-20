# SPDX-License-Identifier: Apache-2.0
# Sourceable by a recipe script: names a parallel layout by its two sizes.
#
#   source "$root/scripts/tp-layout.sh"; read -r tp dp < <(tp_layout_sizes "${LAYOUT:-tp4}")
#
# TP is how far a layer's weights are split over the GPUs (width); DP is how many
# whole-model replicas serve requests. docs/gfx908_tp_layout_report.md has what each
# costs on four MI100s and how to choose for a new model.
tp_layout_names() { echo "tp4 tp2dp2 dp4 tp1"; }
tp_layout_sizes() {
  case "${1:-tp4}" in
    ""|tp4) echo "4 1" ;;
    tp2dp2) echo "2 2" ;;
    dp4) echo "1 4" ;;
    tp1) echo "1 1" ;;
    *) return 2 ;;
  esac
}
