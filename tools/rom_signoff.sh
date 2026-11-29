#!/bin/bash
# DRC (IHP SG13G2 KLayout deck, main tables) and LVS (IHP deck) of a generated ROM macro.
#   tools/rom_signoff.sh drc  macro.gds TOPCELL report.lyrdb
#   tools/rom_signoff.sh lvs  macro.gds TOPCELL netlist.cir report.lvsdb
# Needs KLayout >= 0.30.5 (KLAYOUT_DIR: a Qt-free build works, via strmrun + kl_drc_batch.rb),
# IHP_PDK (ihp-sg13g2 directory of IHP-Open-PDK) and KLAYOUT_SRC (KLayout source tree, for the
# DRC/LVS DSL sources that a Qt-free build does not embed).
set -e
K=${KLAYOUT_DIR:-/home/claude/ext/klayout-0.30}
PDK=${IHP_PDK:-/home/claude/ext/ihp/ihp-sg13g2}
export LD_LIBRARY_PATH=$K
HERE=$(dirname "$(realpath "$0")")
mode=$1; gds=$(realpath "$2"); top=$3
if [ "$mode" = drc ]; then
  D=$PDK/libs.tech/klayout/tech/drc; rep=$(realpath -m "$4")
  DECK=$D/ihp-sg13g2.drc DECKVARS="threads=2;drc_json_default=$D/rule_decks/sg13g2_tech_default.json;drc_json=$PDK/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech_mod.json;run_mode=deep;precheck_drc=false;disable_extra_rules=true;no_feol=false;no_beol=false;no_offgrid=false;no_angle=false;density_sanity=false;density=false;no_forbidden=false;no_pin=false;no_recommended=false;topcell=$top;input=$gds;report=$rep;log=$rep.log;tables=main" \
    $K/strmrun "$HERE/kl_drc_batch.rb"
else
  D=$PDK/libs.tech/klayout/tech/lvs; net=$(realpath "$4"); rep=$(realpath -m "$5")
  DECK=$D/sg13g2.lvs DECKVARS="run_mode=deep;no_net_names=false;spice_comments=false;net_only=false;top_lvl_pins=true;no_simplify=false;no_series_res=false;no_parallel_res=false;combine_devices=false;disable_tap_extraction=false;purge=false;purge_nets=false;purge_devices=false;topcell=$top;input=$gds;schematic=$net;report=$rep;target_netlist=$rep.ext.cir;ignore_top_ports_mismatch=false;implicit_nets=" \
    $K/strmrun "$HERE/kl_drc_batch.rb"
fi
