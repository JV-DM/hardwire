#!/bin/bash
# DRC (IHP SG13G2 KLayout deck, main tables) and LVS (IHP deck) of a generated ROM macro.
#
#   tools/rom_signoff.sh drc  macro.gds TOPCELL report.lyrdb
#   tools/rom_signoff.sh lvs  macro.gds TOPCELL netlist.cir report.lvsdb
#
# Needs IHP_PDK = the ihp-sg13g2 folder of a checkout of github.com/IHP-GmbH/IHP-Open-PDK, and
# KLayout >= 0.30.5 with Ruby: either `klayout` on PATH, or a Qt-free build in KLAYOUT_DIR (its
# `strmrun` is used, with KLAYOUT_SRC pointing at the KLayout source tree for the DRC language).
set -e
: "${IHP_PDK:?set IHP_PDK to the ihp-sg13g2 folder of IHP-Open-PDK}"
HERE=$(dirname "$(realpath "$0")")
mode=$1; gds=$(realpath "$2"); top=$3
if [ "$mode" = drc ]; then
  D=$IHP_PDK/libs.tech/klayout/tech/drc; rep=$(realpath -m "$4")
  DECK=$D/ihp-sg13g2.drc
  VARS="threads=2;drc_json_default=$D/rule_decks/sg13g2_tech_default.json;drc_json=$IHP_PDK/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech_mod.json;run_mode=deep;precheck_drc=false;disable_extra_rules=true;no_feol=false;no_beol=false;no_offgrid=false;no_angle=false;density_sanity=false;density=false;no_forbidden=false;no_pin=false;no_recommended=false;topcell=$top;input=$gds;report=$rep;log=$rep.log;tables=main"
else
  D=$IHP_PDK/libs.tech/klayout/tech/lvs; net=$(realpath "$4"); rep=$(realpath -m "$5")
  DECK=$D/sg13g2.lvs
  VARS="run_mode=deep;no_net_names=false;spice_comments=false;net_only=false;top_lvl_pins=true;no_simplify=false;no_series_res=false;no_parallel_res=false;combine_devices=false;disable_tap_extraction=false;purge=false;purge_nets=false;purge_devices=false;topcell=$top;input=$gds;schematic=$net;report=$rep;target_netlist=$rep.ext.cir;ignore_top_ports_mismatch=false;implicit_nets="
fi
if [ -n "$KLAYOUT_DIR" ]; then
  export LD_LIBRARY_PATH=$KLAYOUT_DIR:$LD_LIBRARY_PATH
  DECK=$DECK DECKVARS="$VARS" "$KLAYOUT_DIR/strmrun" "$HERE/kl_drc_batch.rb" 2>&1 | grep -v "pcell_declaration\|tlXMLParser\|platform dependent"
else
  args=(); IFS=';' read -ra kv <<< "$VARS"; for x in "${kv[@]}"; do args+=(-rd "$x"); done
  klayout -b -r "$DECK" "${args[@]}"
fi
