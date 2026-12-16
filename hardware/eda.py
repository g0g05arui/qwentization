#!/usr/bin/env python3
"""Shared ASAP7 flow: Yosys synthesis, OpenROAD activity-based power, run checks, HardFloat sources."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PDK = ROOT / "tools/eda/asap7/flow/platforms/asap7"
HARD = ROOT / "tools/eda/hardfloat"
HARDFLOAT_ARCHIVE = "HardFloat-1.zip"
HARDFLOAT_SHA256 = "6b3757c9fbfa2230c6a2b84605e39372cb589dd7500e979c4f0b8ecc8a03b14b"
FP_SOURCES = ["HardFloat_primitives", "HardFloat_rawFN", "isSigNaNRecFN", "fNToRecFN",
              "recFNToRecFN", "iNToRecFN", "recFNToFN", "mulAddRecFN", "RISCV/HardFloat_specialize"]


def run(command, log, env=None):
    print("+", " ".join(map(str, command)), flush=True)
    with log.open("w") as handle:
        process = subprocess.run(list(map(str, command)), cwd=ROOT, env=env,
                                 stdout=handle, stderr=subprocess.STDOUT)
    if process.returncode:
        print(log.read_text()[-12000:])
        raise RuntimeError(f"Command failed ({process.returncode}); see {log}")


def hardfloat():
    """Download (pinned hash) and extract the HardFloat sources; return (verilog files, include dirs)."""
    HARD.mkdir(parents=True, exist_ok=True)
    archive = HARD / HARDFLOAT_ARCHIVE
    if not archive.exists():
        with urlopen(f"https://www.jhauser.us/arithmetic/{HARDFLOAT_ARCHIVE}", timeout=30) as response:
            archive.write_bytes(response.read())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != HARDFLOAT_SHA256:
        raise ValueError("HardFloat archive hash mismatch")
    source = HARD / "HardFloat-1/source"
    files = [f"{name}.v" for name in FP_SOURCES]
    includes = ["HardFloat_consts.vi", "HardFloat_localFuncs.vi", "RISCV/HardFloat_specialize.vi"]
    with ZipFile(archive) as package:
        for path in files + includes:
            if not (source / path).exists():
                package.extract(f"HardFloat-1/source/{path}", HARD)
    return [source / name for name in files], [source, source / "RISCV"]


def merge_libraries(build):
    libs = sorted((PDK / "lib/NLDM").glob("*_RVT_TT_*.lib"))
    if len(libs) != 5:
        raise RuntimeError("Run hardware/setup_asap7.py first; need five TT RVT libraries")
    merged = ""
    for index, path in enumerate(libs):
        text = path.read_text()
        first = re.search(r"\n\s*cell\s*\(", text)
        if first is None:
            raise RuntimeError(f"No cells in {path}")
        if index == 0:
            merged = text[:first.start()]
        merged += text[first.start():text.rfind("}")]
    merged += "\n}\n"
    build.mkdir(parents=True, exist_ok=True)
    target = build / "asap7_tt.lib"
    target.write_text(merged)
    return target, libs


def synthesize(sources, top, build, *, include_dirs=(), parameters=None, output_top=None, delay=1000):
    """Map to ASAP7 RVT TT; writes build/baseline_mapped.v and zero-delay cell models build/asap7_functional.v."""
    liberty, libs = merge_libraries(build)
    constraint = build / "abc.constr"
    # Capacitance is in the Liberty units (fF); this load is only an ABC mapping
    # constraint. The actual power analysis below uses the stated output load.
    constraint.write_text("set_driving_cell BUFx2_ASAP7_75t_R\nset_load 1.0\n")
    script = build / "synth.ys"
    include_flags = " ".join(f'-I{path}' for path in include_dirs)
    read_rtl = "\n".join(f'read_verilog -sv {include_flags} "{path}"' for path in sources)
    settings = " ".join(f"-set {name} {value}" for name, value in (parameters or {}).items())
    overrides = f"chparam {settings} {top}" if settings else ""
    script.write_text(f"""
read_liberty -lib {liberty}
{read_rtl}
{overrides}
synth -top {top} -flatten
rename -top {output_top or top}
dfflibmap -liberty {liberty}
abc -liberty {liberty} -constr {constraint} -D {delay}
clean
hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L
check -assert
stat -liberty {liberty}
write_verilog -noattr -noexpr {build / 'baseline_mapped.v'}
write_json {build / 'baseline_mapped.json'}
design -reset
read_liberty -ignore_miss_func -ignore_miss_dir {liberty}
write_verilog {build / 'asap7_functional.v'}
""")
    run(["yosys", "-s", script], build / "synthesis.log")
    for path in [build / "baseline_mapped.v", build / "asap7_functional.v"]:
        path.write_text("`timescale 1ps/1ps\n" + path.read_text())
    return libs


def power(openroad, directory, libs, *, build, top, inputs, scope):
    """OpenSTA timing + VCD-annotated power over the manifest's [begin_ps, end_ps] window."""
    manifest = json.loads((directory / "manifest.json").read_text())
    commands = [
        f"read_lef {{{PDK / 'lef/asap7_tech_1x_201209.lef'}}}",
        f"read_lef {{{PDK / 'lef/asap7sc7p5t_28_R_1x_220121a.lef'}}}",
        *[f"read_liberty {{{path}}}" for path in libs],
        f"read_verilog {{{build / 'baseline_mapped.v'}}}",
        f"link_design {top}",
        # ASAP7 has ps/fF library units; report_units is preserved in the log.
        "report_units",
        f"create_clock -name core -period {manifest['clock_period_ps']} [get_ports clk]",
        f"set_input_delay 100 -clock core [get_ports {{{inputs}}}]",
        f"set_input_transition 20 [get_ports {{{inputs}}}]",
        "set_clock_transition 20 [get_clocks core]",
        "set_output_delay 100 -clock core [all_outputs]",
        "set_load 1.0 [all_outputs]",
        "set_propagated_clock [get_clocks core]",
        "check_setup",
        "report_checks -path_delay max -group_path_count 5 -digits 6",
        "report_worst_slack -max -digits 6",
        f"read_vcd -scope {scope} -begin_time {manifest['begin_ps']} -end_time {manifest['end_ps']} {{{directory / 'activity.vcd'}}}",
        "report_activity_annotation",
        f"report_activity_annotation -report_unannotated > {{{directory / 'unannotated.txt'}}}",
        f"report_power -digits 9 > {{{directory / 'power.txt'}}}",
        f"report_power -format json -digits 9 > {{{directory / 'power.json'}}}",
        "report_design_area",
        "exit",
    ]
    script = directory / "power.tcl"
    script.write_text("\n".join(commands) + "\n")
    run([openroad, "-exit", "-no_init", script], directory / "openroad.log")
    # Preserve compressed evidence rather than retaining huge uncompressed VCDs.
    with (directory / "activity.vcd").open("rb") as source:
        with gzip.open(directory / "activity.vcd.gz", "wb") as dest:
            shutil.copyfileobj(source, dest)
    # Keep the script directly replayable with the archived trace.
    script.write_text(script.read_text().replace("activity.vcd}", "activity.vcd.gz}"))
    (directory / "activity.vcd").unlink()


def read_run(directory):
    """Check one power run (gate sim passed, window and clock consistent, slack met, full VCD annotation) and normalize."""
    manifest = json.loads((directory / "manifest.json").read_text())
    powers = json.loads((directory / "power.json").read_text())["Total"]
    log = (directory / "openroad.log").read_text()
    simulation = (directory / "gate_simulation.log").read_text()
    if f"PASS outputs={manifest['outputs']} cycles={manifest['cycles']}" not in simulation:
        raise RuntimeError(f"No matching successful gate simulation: {directory}")
    window = re.search(r"begin_ps=(\d+) end_ps=(\d+)", simulation)
    if not window or (int(window[1]), int(window[2])) != (manifest["begin_ps"], manifest["end_ps"]):
        raise RuntimeError(f"Simulation/normalization time-window mismatch: {directory}")
    if manifest["end_ps"] - manifest["begin_ps"] != manifest["cycles"] * manifest["clock_period_ps"]:
        raise RuntimeError(f"Clock/duration mismatch: {directory}")
    slack = re.search(r"worst slack max\s+([-+\deE.]+)", log)
    if not slack:
        raise RuntimeError(f"Missing timing slack: {directory}")
    slack = float(slack[1])
    if slack < 0:
        raise RuntimeError(f"Clock target not met: {directory}, slack {slack} ps")
    annotations = {k: int(v) for k, v in re.findall(r"^\s*(vcd|unannotated)\s+(\d+)\s*$", log, re.M)}
    if annotations.get("unannotated", 1) != 0 or annotations.get("vcd", 0) == 0:
        raise RuntimeError(f"Incomplete VCD activity annotation: {directory}, {annotations}")
    seconds = (manifest["end_ps"] - manifest["begin_ps"]) * 1e-12
    dynamic = powers["internal"] + powers["switching"]
    if not math.isfinite(dynamic) or dynamic <= 0:
        raise RuntimeError(f"Nonpositive dynamic power: {directory}")
    return {
        "mode": manifest["mode"], "seed": manifest["seed"],
        "blocks": manifest["blocks"], "cycles_per_block": manifest["cycles"] / manifest["blocks"],
        "duration_s": seconds, "dynamic_power_w": dynamic,
        "leakage_power_w": powers["leakage"],
        "dynamic_pj_per_block": dynamic * seconds / manifest["blocks"] * 1e12,
        "leakage_pj_per_block": powers["leakage"] * seconds / manifest["blocks"] * 1e12,
        "worst_slack_ps": slack, "vcd_annotated_pins": annotations["vcd"],
        "unannotated_pins": annotations["unannotated"],
    }
