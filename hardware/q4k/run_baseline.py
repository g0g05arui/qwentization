#!/usr/bin/env python3
"""Reproducible native synthesis, verification, and activity-based power flow."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess

from vectors import generate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = HERE / "build"
PDK = ROOT / "tools/eda/asap7/flow/platforms/asap7"


def run(command, log, env=None):
    print("+", " ".join(map(str, command)), flush=True)
    with log.open("w") as handle:
        process = subprocess.run(list(map(str, command)), cwd=ROOT, env=env,
                                 stdout=handle, stderr=subprocess.STDOUT)
    if process.returncode:
        print(log.read_text()[-12000:])
        raise RuntimeError(f"Command failed ({process.returncode}); see {log}")


def merge_libraries(build=BUILD):
    libs = sorted((PDK / "lib/NLDM").glob("*_RVT_TT_*.lib"))
    if len(libs) != 5:
        raise RuntimeError("Run setup_asap7.py first; need five TT RVT libraries")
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


def synthesize(sources=None, top="q4k_baseline", build=BUILD, *,
               include_dirs=(), parameters=None, output_top=None, delay=1000):
    liberty, libs = merge_libraries(build)
    sources = sources or [HERE / "rtl/q4k_baseline.sv"]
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


def compile_testbench(gate=False):
    output = BUILD / ("baseline_gate" if gate else "baseline_rtl")
    sources = [BUILD / "baseline_mapped.v"] if gate else [HERE / "rtl/q4k_baseline.sv"]
    if gate:
        # Generate zero-delay functional cell models directly from the exact
        # Liberty file used for mapping. Upstream timing-check models use
        # delayed_* nets not supported by Icarus without timing-check handling.
        sources.append(BUILD / "asap7_functional.v")
    run(["iverilog", "-g2012", "-Wall", "-s", "baseline_tb", "-o", output,
         *sources, HERE / "tb/baseline_tb.sv"],
        BUILD / ("compile_gate.log" if gate else "compile_rtl.log"))
    return output


def simulate(binary, directory, dump=False):
    command = ["vvp", binary, f"+program={directory / 'program.hex'}",
               f"+expected={directory / 'expected.hex'}"]
    if dump:
        command.append(f"+vcd={directory / 'activity.vcd'}")
    run(command, directory / ("gate_simulation.log" if dump else f"{binary.name}.log"))


def power(openroad, directory, libs, *, build=BUILD, top="q4k_baseline",
          inputs="opcode* dst* src_a* src_b* use_data data* commit rst",
          scope="baseline_tb/dut"):
    manifest = json.loads((directory / "manifest.json").read_text())
    commands = [
        f"read_lef {{{PDK / 'lef/asap7_tech_1x_201209.lef'}}}",
        f"read_lef {{{PDK / 'lef/asap7sc7p5t_28_R_1x_220121a.lef'}}}",
        *[f"read_liberty {{{path}}}" for path in libs],
    ]
    commands += [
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["synth", "validate", "activity", "power", "measure", "all"], default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "results/asap7_q4k_baseline")
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[471, 472, 473])
    parser.add_argument("--openroad", type=Path,
                        default=ROOT / "tools/eda/install/bin/openroad")
    args = parser.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    if args.stage in ["synth", "all"]:
        libs = synthesize()
    else:
        libs = sorted((PDK / "lib/NLDM").glob("*_RVT_TT_*.lib"))
    if args.stage in ["validate", "all"]:
        rtl = compile_testbench()
        gate = compile_testbench(gate=True)
        for mode in ["packed", "predecoded"]:
            directory = BUILD / "validation" / mode
            generate(directory, 471, 256, mode, directed=True)
            simulate(rtl, directory)
            simulate(gate, directory)
    if args.stage in ["activity", "power", "measure", "all"]:
        gate = compile_testbench(gate=True) if args.stage != "power" else None
        args.out.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            for mode in ["packed", "predecoded"]:
                directory = args.out / f"{mode}_{seed}"
                if args.stage != "power":
                    generate(directory, seed, args.blocks, mode)
                    simulate(gate, directory, dump=True)
                if args.stage != "activity":
                    power(args.openroad, directory, libs)
        if args.stage == "activity":
            return
        for name in ["synthesis.log", "synth.ys", "baseline_mapped.v"]:
            shutil.copy2(BUILD / name, args.out / name)
        for mode in ["packed", "predecoded"]:
            destination = args.out / "validation" / mode
            destination.mkdir(parents=True, exist_ok=True)
            for name in ["manifest.json", "baseline_rtl.log", "baseline_gate.log"]:
                source = BUILD / "validation" / mode / name
                if source.exists():
                    shutil.copy2(source, destination / name)
        versions = {}
        for name, command in {
            "yosys": ["yosys", "-V"], "iverilog": ["iverilog", "-V"],
            "openroad": [str(args.openroad), "-version"],
            "openroad_revision": ["git", "-C", str(ROOT / "tools/eda/OpenROAD"), "rev-parse", "HEAD"],
            "opensta_revision": ["git", "-C", str(ROOT / "tools/eda/OpenROAD/openroad/sta"), "rev-parse", "HEAD"],
        }.items():
            completed = subprocess.run(command, capture_output=True, text=True)
            versions[name] = (completed.stdout + completed.stderr).splitlines()[0]
        versions["host_platform"] = platform.platform()
        versions["host_architecture"] = platform.machine()
        versions["measured_at_utc"] = datetime.now(timezone.utc).isoformat()
        versions["bazel_version"] = (ROOT / "tools/eda/OpenROAD/.bazelversion").read_text().strip()
        versions["asap7"] = json.loads((ROOT / "tools/eda/asap7/manifest.json").read_text())
        versions["source_sha256"] = {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(HERE.rglob("*"))
            if path.is_file() and "build" not in path.parts and "__pycache__" not in path.parts
        }
        (args.out / "environment.json").write_text(json.dumps(versions, indent=2) + "\n")


if __name__ == "__main__":
    main()
