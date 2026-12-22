"""Run the original measured straight or L-shaped dual chalk task with two xArm6s."""
import argparse

from mobile_chalk import run

MARKER_X=(-.39,-.50)
MARKER_OFFSET=.14

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--straight",action="store_true",help="Stop after the first 4 m partition")
    parser.add_argument("--length-m", type=float, default=4.)
    parser.add_argument("--door-start-m", type=float, default=1.543)
    parser.add_argument("--door-end-m", type=float, default=2.457)
    args=parser.parse_args()
    run(corner=not args.straight,layout="xarm6",joint_stem="xarm_joint",joint_count=6,
        marker_x=MARKER_X,marker_offset=MARKER_OFFSET,output_prefix="xarm6_chalk",normal_force=2.,ik_tolerance=.000003,lift_samples=120,
        partition_length=args.length_m, opening=(args.door_start_m,args.door_end_m))
