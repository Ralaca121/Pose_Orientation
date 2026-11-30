import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/virtuoso/Documents/robotics_coursework/Pose_Orientation/install/vision_pose'
