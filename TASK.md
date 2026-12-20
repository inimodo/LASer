# LASer — Project task

Build a local, Windows 11 x64 workflow that produces one editable, textured Blender scene from metric aerial LAS/LAZ or ROS1 and mobile LiDAR. Support datasets in the 1–10 GB range. The target workstation has a Ryzen 9 9950X3D, 64 GB RAM, RTX 5080 and RTX 5060 with 16 GB each.

## Priorities

1. Preserve whole buildings across tiles and recover detailed facades from scan evidence. Keep roof steps, courtyards, ledges and recesses where the data supports them.
2. Use local models to separate and classify individual objects. Group Blender objects into useful main collections and subcollections. Keep estimates distinguishable from measured data.
3. Deliver only `scene.blend` with packed textures, metric scale, original placement relative to the scan origin, inspection data and safe viewport settings. Support optional georeferenced orthophotos, registered ground photos and scan RGB.
4. Keep one small project input node per graph with separate inspectable and repeatable stages. Keep installation independent of ComfyUI’s Python.
5. Stream point data and bound CPU, GPU and temporary storage demands. Use available CUDA devices where supported.

## Acceptance checks

- Reconstruct an ornate multi-tile hall and small neighboring objects. Verify that every accepted aerial solid is classified, connected, closed, consistent in winding, supported by scan samples and touching accepted terrain. Reject unknown or failed objects. Terrain and roads can be open surfaces.
- Process a moving ROS1 drive without orthophotos. Support both TF or odometry-aligned PointCloud2 and calibrated raw Ouster packets. Preserve street-facing surfaces where only one side was scanned.
- Open the actual Blender files and inspect geometry, hierarchy, packed images and embedded report. Test setup and both workflows in Windows automation.
- Record limitations and separate simulated, CPU, Blender and physical GPU results in PROGRESS.md. Check resource use on representative hardware before claiming full-campus performance.
