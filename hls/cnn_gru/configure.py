"""Stage the checked-in CNN-GRU files for AMD Vitis HLS 2026.2."""

import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for generated Vitis inputs")
    args = parser.parse_args()

    inputs = Path(__file__).resolve().parent
    output = args.output.resolve()
    if any(char.isspace() for char in output.as_posix()):
        parser.error("choose an output path without spaces because Vitis splits source paths at spaces")

    files = (
        "src/kernel.cpp",
        "src/kernel.h",
        "src/testbench.cpp",
        "fixtures/cnn-gru/model_data.h",
        "fixtures/cnn-gru/vectors.txt",
        "fixtures/cnn-gru/cosim_vectors.txt",
    )
    for name in files:
        source, destination = inputs / name, output / name
        if source != destination:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)

    src = (output / "src").as_posix()
    fixtures = (output / "fixtures/cnn-gru").as_posix()
    include_flags = f"-I{src} -I{fixtures}"
    config = f"""part=xck26-sfvc784-2LV-c

[hls]
flow_target=vivado
clock=4ns
syn.top=recurrent_frame
syn.file={src}/kernel.cpp
syn.cflags={include_flags}
syn.csimflags={include_flags}
tb.file={src}/testbench.cpp
tb.file={fixtures}/vectors.txt
tb.cflags=-I{src}
package.output.format=ip_catalog
package.output.syn=false
tb.file={fixtures}/cosim_vectors.txt
cosim.argv=cosim_vectors.txt
package.ip.name=cnn_gru_h32
"""
    config_path = output / "hls.cfg"
    config_path.write_text(config, encoding="utf-8")
    print(config_path)


if __name__ == "__main__":
    main()
