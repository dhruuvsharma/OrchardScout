"""Drone <-> ground-station link: the drone streams video and telemetry, a computer on the
ground runs every model and sends velocity commands back.

This is how small drones with offboard compute are flown (a Tello streams H.264 over Wi-Fi
and takes ``rc`` commands; a PX4 / ArduPilot drone streams RTP video from a companion
computer and takes MAVLink velocity set-points). The ground station
(``scripts/ground_station.py``) talks to a :class:`~orchardscout.link.ground.DroneLink`:

* :class:`~orchardscout.link.ground.UdpDroneLink`: our own small protocol over UDP, served
  by the simulated drone (:mod:`orchardscout.link.sim_drone`, ``scripts/sim_drone.py``) and
  meant for a companion computer on a real drone;
* :class:`~orchardscout.link.tello.TelloLink`: a DJI / Ryze Tello (SDK 2.0), written to the
  SDK documentation but **not yet tested on a drone**;
* :class:`~orchardscout.link.video_file.VideoFileLink`: a recorded video (e.g. the phone
  video test), frames only, no commands.

Protocol (:mod:`orchardscout.link.transport`): video frames are H.264 (or JPEG) access
units, split into UDP datagrams with a 24-byte header (frame number, capture time,
fragment index); a frame with a missing fragment is dropped, as a real decoder would show
it broken. Telemetry and commands are small JSON datagrams. Every command carries the
number of the frame it was computed from, so latency is measured end to end.
:class:`~orchardscout.link.transport.NetEm` emulates Wi-Fi on the sending side: delay,
jitter, packet loss and a bandwidth limit.
"""
