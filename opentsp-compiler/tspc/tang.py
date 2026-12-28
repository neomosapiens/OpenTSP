# SPDX-License-Identifier: Apache-2.0
"""Compile an ONNX step through the native pipeline and link an indexed DMA image."""
import argparse
from pathlib import Path

from .contracts import CompilationError, DeploymentConfig
from .pipeline import compile_onnx


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", type=Path, help="static step with two scalar controls and an index result")
    cli.add_argument("-o", "--output", type=Path, required=True, help="new package directory")
    cli.add_argument("--profile", default="tang138k")
    cli.add_argument("--end-token", type=int, default=65535, help="stop index (65535 disables the stop check)")
    cli.add_argument("--mxm32", action="store_true",
                     help="accept FP16 operands, block-32 FP32 accumulation, ordered reductions and RSqrt")
    cli.add_argument("--optimize", action=argparse.BooleanOptionalAction, default=True)
    args = cli.parse_args()
    config = DeploymentConfig(profile=args.profile, optimize=args.optimize, approximate_f32_matmul=args.mxm32)
    try:
        result = compile_onnx(args.step, work_dir=args.output, config=config, stop_index=args.end_token)
    except CompilationError as error:
        cli.error(str(error))
    print(f"{result.path}  sha256={result.identity}")


if __name__ == "__main__":
    main()
