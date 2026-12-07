Encoding.default_external = "UTF-8"
Encoding.default_internal = "UTF-8"
# Run a KLayout DRC/LVS deck with a Qt-free KLayout build (strmrun):
#   strmrun kl_drc_batch.rb  with env DECK=<deck> and DECKVARS="name=value;name=value"
# Loads the DRC/LVS DSL sources from the KLayout source tree, expands "# %include" lines
# (as the macro interpreter does) and evaluates the deck inside a DRC (or LVS) engine.
# batch shims: no layout views exist in a Qt-free build
module RBA
  class CellView; def self.active; nil; end; end unless const_defined?(:CellView)
  class LayoutView; def self.current; nil; end; end unless const_defined?(:LayoutView)
end
src = File.join(ENV["KLAYOUT_SRC"] || abort("set KLAYOUT_SRC to the KLayout source tree"), "src")
Dir[File.join(src, "drc/drc/built-in-macros/_drc_*.rb")].sort.each { |f| load f }
lvs = ENV["DECK"].end_with?(".lvs")
Dir[File.join(src, "lvs/lvs/built-in-macros/_lvs_*.rb")].sort.each { |f| load f } if lvs
(ENV["DECKVARS"] || "").split(";").each do |kv|
  k, v = kv.split("=", 2)
  eval("$#{k} = v") if k && !k.empty?
end
def expand(path)
  dir = File.dirname(path)
  File.read(path, encoding: "UTF-8").lines.map do |l|
    if l =~ /^\s*#\s*%include\s+(\S+)/
      inc = $1
      inc = File.join(dir, inc) unless inc.start_with?("/")
      expand(inc)
    else
      l
    end
  end.join
end
deck = File.expand_path(ENV["DECK"])
text = expand(deck)
# optional statements run just before an LVS deck compares the netlists, e.g. to treat foundry IP
# (SRAM macros, I/O cells) as black boxes: LVS_PRE_COMPARE='blank_circuit("RM_*");flatten_circuit("x")'
if lvs && ENV["LVS_PRE_COMPARE"] && !ENV["LVS_PRE_COMPARE"].empty?
  text = text.gsub(/^(\s*)success = compare/) { "#{$1}#{ENV["LVS_PRE_COMPARE"].gsub(";", "\n" + $1)}\n#{$1}success = compare" }
end
eng = lvs ? LVS::LVSEngine::new : DRC::DRCEngine::new
eng._start((lvs ? "LVS: " : "DRC: ") + deck)
begin
  eng.instance_eval(text, deck)
ensure
  eng._finish
end
