"""Check the lightweight runtime and an existing model without inference."""


def main():
    # These imports intentionally exercise client dependencies, never Torch.
    import cv_bridge  # noqa: F401
    import numpy  # noqa: F401
    import PIL  # noqa: F401
    import rclpy  # noqa: F401
    import tf2_ros  # noqa: F401
    from nav2_msgs.action import FollowPath  # noqa: F401

    from integrations.arena.client import arguments

    args, _ = arguments()
    from integrations.arena.transport import InternNavTransport

    model = InternNavTransport(args.server_url, args.request_timeout, args.request_timeout)
    try:
        model.health().result(timeout=args.request_timeout + 1.0)
    finally:
        model.close()
    print('Jazzy client dependencies and InternNav HTTP service available; '
          'episode readiness additionally requires synchronized RGB/depth, camera info and TF')


if __name__ == '__main__':
    main()
