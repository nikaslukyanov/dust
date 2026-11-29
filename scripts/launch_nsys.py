"""Launch a source-snapshot Nsight Systems calibration on one Insomnia L40S."""
import sys

if __name__ == '__main__' and '--dry-run' in sys.argv[1:]:
    sys.dont_write_bytecode = True

from gpu_diagnostics import diagnostic_arguments, diagnostic_plan, parse_args
from launch_diagnostics import launch


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv, launcher=True, paired=True)
    plan = diagnostic_plan(args)
    plan['nsys'] = str(args.nsys.resolve())
    inner = ['--output', str(args.output.resolve() / 'nsys'), '--nsys', plan['nsys'], *diagnostic_arguments(plan)]
    return launch(args, plan, 'nsys_calibration', inner, route=('nsys',))


if __name__ == '__main__':
    raise SystemExit(main())
