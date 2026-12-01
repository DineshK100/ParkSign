"""Headless end-to-end check of the typed-command node (no window): each argument is typed in turn.
    python3 scripts/chat_smoke.py "which spots are free?" "back in near the entrance"
Needs sim + navigation + lot_map running and `ollama serve`."""
import queue
import sys
import threading
import time

import rclpy

from signpark_interaction.chat_ui import ChatNode

rclpy.init()
q = queue.Queue()
node = ChatNode(q)
threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()


def drain(t):
    end = time.time() + t
    while time.time() < end:
        try:
            print('   ', *q.get(timeout=0.5), flush=True)
        except queue.Empty:
            pass


time.sleep(3)
drain(2)
for cmd in sys.argv[1:]:
    print('>', cmd, flush=True)
    node.on_command(cmd)
    time.sleep(2)
    while node.goal_handle is not None:
        drain(2)
    drain(3)
rclpy.try_shutdown()
