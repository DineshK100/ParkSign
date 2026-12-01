"""Type-to-park window: type a request ("back in somewhere near the entrance"), the local LLM turns it
into a structured request, a legal spot is chosen from the live lot map, and the park action runs.

    ros2 run signpark_interaction chat                                   # qwen2.5vl:3b (same model as the sign reader)
    ros2 run signpark_interaction chat --ros-args -p parser:=keywords     # no LLM

Needs the simulator, navigation and lot_map running (README section 3) and `ollama serve`.
Params: model, host, parser (llm|keywords), default_method (planner|rl|rl_handoff), timeout (s, 300),
        keep_alive (Ollama; '30m' default). On a machine with < 12 GB of RAM and no GPU, unload the model
        once after the sign-reading scan (`ollama stop qwen2.5vl:3b`): reading images grows it to ~5 GB
        and Gazebo then swaps until driving times out; reloaded for text only it stays ~3 GB.
        keep_alive '0' (unload after every request) is not a fix: Ollama hung under memory pressure.
"""
import queue
import threading
import tkinter as tk
from tkinter import scrolledtext

import rclpy
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

from signpark_interaction.commands import (NICE, KeywordParser, LLMParser, choose, request_dict,
                                           spots_from_msg)
from signpark_msgs.action import Park
from signpark_msgs.msg import LotState


class ChatNode(Node):
    def __init__(self, ui_queue):
        super().__init__('park_chat')
        p = self.declare_parameter
        self.model = p('model', 'qwen2.5vl:3b').value   # the sign reader's model: one model for both
        host = p('host', 'http://localhost:11434').value
        kind = p('parser', 'llm').value
        self.default_method = p('default_method', 'planner').value
        keep = p('keep_alive', '30m').value
        # s per request; a CPU-only machine shared with the Gazebo window can need 1-2 min
        timeout = float(p('timeout', 300.0).value)
        self.parser = (KeywordParser() if kind == 'keywords'
                       else LLMParser(self.model, host, timeout=timeout, keep_alive=keep))
        self.ui = ui_queue
        self.lot = None
        self.car_xy = None
        self.goal_handle = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(LotState, '/signpark/lot_state', self.on_lot, latched)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.sel_pub = self.create_publisher(String, '/signpark/selected_spot', 10)
        self.client = ActionClient(self, Park, '/signpark/park')

    def say(self, text, tag='bot'):
        self.ui.put((tag, text))

    def on_lot(self, m):
        first = self.lot is None
        self.lot = m
        if first:
            self.say(f'lot map received ({len(m.spots)} spots).', 'info')

    def on_odom(self, m):
        self.car_xy = (m.pose.pose.position.x, m.pose.pose.position.y)

    # runs in a worker thread
    def on_command(self, text):
        req = self.parser.parse(text)
        lat = f' ({self.parser.last_latency:.1f} s)' if self.parser.name == 'llm' else ''
        d = request_dict(req)
        shown = ', '.join(f'{k}={v}' for k, v in d.items() if v not in (None, 'any', 'default', []))
        self.say(f'understood{lat}: {shown or "nothing"}', 'info')
        if req.action == 'stop':
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()
                self.say('stopping.')
            else:
                self.say('nothing to stop.')
            return
        if self.lot is None:
            self.say('no lot map yet: is lot_map running?')
            return
        if self.goal_handle is not None and req.action == 'park':
            self.say('still parking; type "stop" first.')
            return
        spots = spots_from_msg(self.lot)
        c = choose(req, spots, self.car_xy)
        if c.spot is None:
            self.say(c.message)
            return
        if req.action != 'park':
            self.say(c.message)
            return
        method = req.method if req.method != 'default' else self.default_method
        self.sel_pub.publish(String(data=c.spot.id))
        self.say(f'{c.message} Parking with {method}...')
        self.park(c.spot.id, method)

    def park(self, spot_id, method):
        if not self.client.wait_for_server(timeout_sec=5.0):
            self.say('park server not available (navigation.launch.py running?).')
            return
        done = threading.Event()
        last = ['']

        def fb(m):
            f = m.feedback
            if f.phase != last[0]:
                last[0] = f.phase
                self.say(f'  {f.phase} ({f.distance_to_goal:.1f} m to go)', 'info')

        def on_result(fut):
            r = fut.result().result
            if r.success:
                self.say(f'parked in {spot_id} ({NICE.get(r.sign_class_used, r.sign_class_used)}): '
                         f'{r.position_error:.2f} m, {r.heading_error:.1f}°, {r.duration:.0f} s.')
            else:
                self.say(f'not parked: {r.message}.')
            self.goal_handle = None
            done.set()

        def on_goal(fut):
            gh = fut.result()
            if not gh.accepted:
                self.say('goal rejected (park server busy?).')
                done.set()
                return
            self.goal_handle = gh
            gh.get_result_async().add_done_callback(on_result)

        self.client.send_goal_async(Park.Goal(spot_id=spot_id, method=method, ignore_sign=False),
                                    feedback_callback=fb).add_done_callback(on_goal)


class ChatWindow:
    def __init__(self, node: ChatNode, ui_queue):
        self.node, self.q = node, ui_queue
        self.root = tk.Tk()
        self.root.title('SignPark: type where to park')
        self.root.geometry('640x440')
        top = tk.Frame(self.root)
        top.pack(fill='x', padx=8, pady=(8, 0))
        what = f'LLM: {node.model}' if node.parser.name == 'llm' else 'keyword parser (no LLM)'
        tk.Label(top, text=f'{what}   default method: {node.default_method}', fg='gray30').pack(side='left')
        self.log = scrolledtext.ScrolledText(self.root, wrap='word', state='disabled', height=18,
                                             font=('DejaVu Sans', 10))
        self.log.pack(fill='both', expand=True, padx=8, pady=6)
        self.log.tag_config('you', foreground='#1f4e9c', font=('DejaVu Sans', 10, 'bold'))
        self.log.tag_config('info', foreground='gray40')
        self.log.tag_config('bot', foreground='black')
        bottom = tk.Frame(self.root)
        bottom.pack(fill='x', padx=8, pady=(0, 8))
        self.entry = tk.Entry(bottom, font=('DejaVu Sans', 11))
        self.entry.pack(side='left', fill='x', expand=True)
        self.entry.bind('<Return>', lambda e: self.send())
        tk.Button(bottom, text='Send', command=self.send).pack(side='left', padx=(6, 0))
        tk.Button(bottom, text='Stop', fg='#a00', command=lambda: self.submit('stop')).pack(side='left', padx=(6, 0))
        self.entry.focus_set()
        self.write('bot', 'Try: "back in somewhere near the entrance", "parallel park", "park in P04", '
                          '"which spots are free?", "stop".')
        self.root.after(100, self.poll)

    def write(self, tag, text):
        self.log.configure(state='normal')
        self.log.insert('end', ('> ' if tag == 'you' else '') + text + '\n', tag)
        self.log.configure(state='disabled')
        self.log.see('end')

    def send(self):
        text = self.entry.get().strip()
        if text:
            self.entry.delete(0, 'end')
            self.submit(text)

    def submit(self, text):
        self.write('you', text)
        threading.Thread(target=self.node.on_command, args=(text,), daemon=True).start()

    def poll(self):
        try:
            while True:
                self.write(*self.q.get_nowait())
        except queue.Empty:
            pass
        self.root.after(100, self.poll)


def main():
    rclpy.init()
    q = queue.Queue()
    node = ChatNode(q)
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()
    try:
        ChatWindow(node, q).root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()          # stops spin() first, so the node is not destroyed under it
        spinner.join(timeout=2.0)
        node.destroy_node()


if __name__ == '__main__':
    main()
