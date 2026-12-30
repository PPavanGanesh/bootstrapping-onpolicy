import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import genesis as gs
import torch

# Default STL points to bundled asset; can be overridden via GENESIS_TABLE_STL

DEFAULT_TABLE_STL = os.environ.get(
    "GENESIS_TABLE_STL",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "lab_table.stl")),
)


def _quat_to_R(wxyz):
    w, x, y, z = wxyz
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )

def _get_bounds_after_rotation(path, scale, quat_wxyz):
    if path and os.path.isfile(path):
        try:
            import trimesh
            mesh = trimesh.load(path)
            if not hasattr(mesh, "vertices"):
                mesh = mesh.dump(concatenate=True)
            verts = np.asarray(mesh.vertices, dtype=np.float32) * float(scale)
            rot = _quat_to_R(np.asarray(quat_wxyz, dtype=np.float32))
            verts_world = verts @ rot.T
            return verts_world.min(axis=0), verts_world.max(axis=0)
        except Exception:
            pass
    mins = np.array([0.0, 0.0, 0.0], dtype=np.float32) * float(scale)
    maxs = np.array([1.2, 0.7, 0.75], dtype=np.float32) * float(scale)
    return mins, maxs

class GenesisStackingEnv(gym.Env):
    def __init__(
        self,
        show_viewer=True,
        render_mode="human",
        backend=None,
        viewer_res=(960, 640),
        camera_res=(128, 128),
        sim_dt=0.002,
        sim_substeps=50,
        table_mesh_path=None,
        table_scale=1.0,
        table_rot=(1, 0, 0, 0),
        workspace_center=None,
        workspace_x_range=0.15,
        workspace_y_range=0.15,
        bin_offset=(0.0, 0.30), 
        debug_camera=False,
        attach_camera_to_hand=False,
        camera_offset=(0.15, 0.0, 0.1),
        camera_lookat_offset=(0.0, 0.0, -0.15),
    ):
        super().__init__()
        self.show_viewer = show_viewer
        self.attach_camera_to_hand = attach_camera_to_hand
        self.camera_offset = np.array(camera_offset, dtype=np.float32)
        self.camera_lookat_offset = np.array(camera_lookat_offset, dtype=np.float32)
        self.viewer_res = tuple(map(int, viewer_res))
        self.camera_res = tuple(map(int, camera_res))
        self.sim_dt = float(sim_dt)
        self.sim_substeps = max(1, int(sim_substeps))
        
        self.table_mesh_path = table_mesh_path or DEFAULT_TABLE_STL
        if self.table_mesh_path and not os.path.isfile(self.table_mesh_path):
            self.table_mesh_path = None
            
        self.table_scale = table_scale
        self.table_rot = table_rot
        self.table_margin_x = 0.18
        self.table_margin_y = 0.12
        self.table_ground_clear = 0.0
        self.base_clearance = 0.001
        self.bin_offset = np.array(bin_offset, dtype=np.float32)
        
        self.workspace_x_range = float(workspace_x_range)
        self.workspace_y_range = float(workspace_y_range)
        
        backend_name = backend or os.environ.get("GENESIS_BACKEND", "cpu")
        if backend_name.lower() in ("cuda", "gpu"):
            self.backend = gs.cuda
        else:
            self.backend = gs.cpu
        
        gs.init(backend=self.backend, logging_level="Warning", logger_verbose_time=False)
        
        self.scene = gs.Scene(
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(1.0, -1.2, 1.2),
                camera_lookat=(0.3, 0.0, 0.6),
                camera_fov=40,
                res=self.viewer_res,
            ),
            sim_options=gs.options.SimOptions(dt=self.sim_dt),
            show_viewer=self.show_viewer,
        )
        
        self.plane = self.scene.add_entity(gs.morphs.Plane())
        self.table_top_z = 0.75
        self.table_bounds = None
        self._add_table_geometry()
        self._configure_workspace(workspace_center)
        
        # --- PHYSICS TUNING ---
        self.kp = np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 4000, 4000], np.float32)
        self.kv = np.array([450, 450, 350, 350, 200, 200, 200, 150, 150], np.float32)
        self.force_min = np.array([-87,-87,-87,-87,-12,-12,-12,-100,-100], np.float32)
        self.force_max = np.array([ 87, 87, 87, 87, 12, 12, 12, 100, 100], np.float32)
        
        self.franka = self.scene.add_entity(
            gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml", pos=(0.0, 0.0, self.table_top_z + self.base_clearance))
        )
        
        self.cubes = []
        colors = [(1,0,0), (0,1,0), (0,0,1)] 
        cube_height = self.table_top_z + 0.025
        for i in range(3):
            cube = self.scene.add_entity(
                gs.morphs.Box(pos=(self.workspace_center[0], self.workspace_center[1], cube_height), size=(0.05, 0.05, 0.05)),
                surface=gs.surfaces.Default(color=(*colors[i], 1.0))
            )
            self.cubes.append(cube)
            
        self.bin = self.scene.add_entity(
            gs.morphs.Box(
                pos=tuple(self.bin_pos.tolist()),
                size=(0.2, 0.2, 0.02),
                fixed=True
            ),
            surface=gs.surfaces.Default(color=(0.2, 0.2, 0.2, 1.0))
        )
        
        self.cam_default_pos = (0.9, -0.6, 1.0)
        self.cam_default_lookat = (
            float(self.workspace_center[0]),
            float(self.workspace_center[1]),
            self.table_top_z + 0.05,
        )
        self.cam = self.scene.add_camera(
            res=self.camera_res,
            pos=self.cam_default_pos,
            lookat=self.cam_default_lookat,
            fov=45,
            GUI=False
        )
        
        self.imu = self.scene.add_sensor(
            gs.sensors.IMU(
                entity_idx=self.franka.idx,
                link_idx_local=self.franka.get_link("hand").idx_local,
            )
        )
        
        self.scene.build()
        self.jnt_names = [
            "joint1","joint2","joint3","joint4","joint5","joint6","joint7",
            "finger_joint1","finger_joint2"
        ]
        self.dofs_idx = [self.franka.get_joint(n).dofs_idx_local[0] for n in self.jnt_names]
        self.franka.set_dofs_kp(self.kp, self.dofs_idx)
        self.franka.set_dofs_kv(self.kv, self.dofs_idx)
        self.franka.set_dofs_force_range(self.force_min, self.force_max, self.dofs_idx)
        
        self.action_space = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "image": spaces.Box(low=0, high=255, shape=(3, self.camera_res[1], self.camera_res[0]), dtype=np.uint8),
            "joints": spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32),
            "goal": spaces.Box(low=0, high=1, shape=(6,), dtype=np.float32),
            "imu": spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
        })
        self.current_stage = 0 
        self.goal_vector = np.zeros(6, dtype=np.float32)
        self.final_success = False
        self.final_hold_counter = 0
        self.final_hold_steps = 20
        self.timestep = 0
        self.layout_id = 0
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        q_home = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04], dtype=np.float32)
        self.franka.set_qpos(q_home, self.dofs_idx)
        self.franka.zero_all_dofs_velocity()
        
        # --- SPAWN LOGIC ---
        # "Sweet Spot": X=0.4, Y=0.07 (Shifted 2cm Right from previous)
        cx, cy = 0.4, 0.07
        
        # Fixed anchors with TRIANGULAR layout
        anchors = [
            [cx, cy - 0.09],        # Red:  Back Left
            [cx + 0.05, cy],        # Green: Forward Middle (+5cm Ahead)
            [cx , cy + 0.09]         # Blue: Back Right
        ]
        
        positions = []
        for i in range(3):
            # +/- 2cm jitter
            jx = np.random.uniform(-0.02, 0.02)
            jy = np.random.uniform(-0.02, 0.02)
            
            pos = np.array([
                anchors[i][0] + jx, 
                anchors[i][1] + jy, 
                self.table_top_z + 0.025
            ])
            positions.append(pos)
                    
        for i, cube in enumerate(self.cubes):
            cube.set_pos(positions[i])
            cube.set_quat((1, 0, 0, 0))
            cube.zero_all_dofs_velocity()
            
        self.current_stage = 0
        self.final_success = False
        self.final_hold_counter = 0
        self.timestep = 0
        self._update_goal()
        
        for _ in range(self.sim_substeps):
            self.scene.step()
            
        return self._get_obs(), {}
        
    def _update_goal(self):
        self.goal_vector = np.zeros(6, dtype=np.float32)
        if self.current_stage == 0:
            self.goal_vector[0] = 1.0
            self.goal_vector[3] = 1.0
        elif self.current_stage == 1:
            self.goal_vector[1] = 1.0
            self.goal_vector[3] = 1.0
        elif self.current_stage == 2:
            self.goal_vector[2] = 1.0
            self.goal_vector[3] = 1.0
        else:
            self.goal_vector[5] = 1.0
        
    def _get_obs(self):
        self._update_camera_pose()
        rgb, _, _, _ = self.cam.render()
        rgb = np.transpose(rgb, (2, 0, 1))
        qpos = self.franka.get_qpos().cpu().numpy()
        ee_link = self.franka.get_link("hand")
        ee_pos = ee_link.get_pos().cpu().numpy()
        ee_quat = ee_link.get_quat().cpu().numpy()
        imu_data = self.imu.read()
        if isinstance(imu_data, dict):
            acc = imu_data["lin_acc"]
            gyro = imu_data["ang_vel"]
        elif hasattr(imu_data, "lin_acc"):
            acc = imu_data.lin_acc
            gyro = imu_data.ang_vel
        else:
            acc, gyro = imu_data
        if isinstance(acc, torch.Tensor): acc = acc.cpu().numpy()
        if isinstance(gyro, torch.Tensor): gyro = gyro.cpu().numpy()
        imu_vec = np.concatenate([acc, gyro])
        cube_pos = np.stack([c.get_pos().cpu().numpy() for c in self.cubes], axis=0)
        cube_quat = np.stack([c.get_quat().cpu().numpy() for c in self.cubes], axis=0)
        pad_pos = self.bin_pos.copy()
        pad_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        success_count = np.array(self.current_stage, dtype=np.int32)
        target_cube_id = np.array(min(self.current_stage, 2), dtype=np.int32)
        layout_id = np.array(self.layout_id, dtype=np.int32)
        timestep = np.array(self.timestep, dtype=np.int32)
        return {
            "image": rgb,
            "joints": qpos,
            "goal": self.goal_vector,
            "imu": imu_vec,
            "ee_pos": ee_pos,
            "ee_quat": ee_quat,
            "cube_pos": cube_pos,
            "cube_quat": cube_quat,
            "pad_pos": pad_pos,
            "pad_quat": pad_quat,
            "success_count": success_count,
            "target_cube_id": target_cube_id,
            "layout_id": layout_id,
            "timestep": timestep,
        }

    def _update_camera_pose(self):
        if not self.attach_camera_to_hand:
            self.cam.set_pose(pos=self.cam_default_pos, lookat=self.cam_default_lookat)
            return
        hand_link = self.franka.get_link("hand")
        ee_pos = hand_link.get_pos().cpu().numpy()
        ee_quat = hand_link.get_quat().cpu().numpy()
        offset = self._rotate_vector(self.camera_offset, ee_quat)
        cam_pos = ee_pos + offset
        lookat = ee_pos + self._rotate_vector(self.camera_lookat_offset, ee_quat)
        self.cam.set_pose(pos=tuple(cam_pos.tolist()), lookat=tuple(lookat.tolist()))

    @staticmethod
    def _rotate_vector(vec, quat):
        w, x, y, z = quat
        vx, vy, vz = vec
        return np.array([
            (1 - 2*(y**2 + z**2))*vx + 2*(x*y - z*w)*vy + 2*(x*z + y*w)*vz,
            2*(x*y + z*w)*vx + (1 - 2*(x**2 + z**2))*vy + 2*(y*z - x*w)*vz,
            2*(x*z - y*w)*vx + 2*(y*z + x*w)*vy + (1 - 2*(x**2 + y**2))*vz
        ], dtype=np.float32)
        
    def step(self, action):
        # If we already completed the final stack, just hold for a few steps
        if self.final_success:
            self.final_hold_counter += 1
            done = self.final_hold_counter > self.final_hold_steps
            self.franka.control_dofs_position(action, self.dofs_idx)
            for _ in range(self.sim_substeps):
                self.scene.step()
            self.timestep += 1
            return self._get_obs(), 0.0, done, False, {}

        self.franka.control_dofs_position(action, self.dofs_idx)
        for _ in range(self.sim_substeps):
            self.scene.step()
        self.timestep += 1
            
        c_pos = [c.get_pos().cpu().numpy() for c in self.cubes]
        q_fingers = self.franka.get_qpos(self.dofs_idx[-2:]).cpu().numpy()
        gripper_width = np.sum(q_fingers)
        gripper_open = gripper_width > 0.02
        
        ee_z = self.franka.get_link("hand").get_pos().cpu().numpy()[2]
        
        active_cube = self.cubes[0 if self.current_stage == 0 else 1]
        try:
            vel = active_cube.get_v()
            if isinstance(vel, torch.Tensor): vel = vel.cpu().numpy()
            speed = np.linalg.norm(vel)
        except:
            speed = 0.0
        is_stable = speed < 0.05
        
        reward = 0.0
        done = False
        
        is_lifted = ee_z > self.table_top_z + 0.25

        if self.current_stage == 0:
            dist_xy = np.linalg.norm(c_pos[0][:2] - self.bin_pos[:2])
            if dist_xy < 0.06 and abs(c_pos[0][2] - (self.bin_pos[2] + 0.025)) < 0.02 and gripper_open and is_stable:
                reward = 1.0
                self.current_stage = 1
                self._update_goal()
                
        elif self.current_stage == 1:
            dist_xy = np.linalg.norm(c_pos[1][:2] - c_pos[0][:2])
            dist_z = c_pos[1][2] - c_pos[0][2]
            if dist_xy < 0.05 and 0.045 < dist_z < 0.06 and gripper_open and is_stable and is_lifted:
                reward = 1.0
                self.current_stage = 2
                self._update_goal()

        elif self.current_stage == 2:
            dist_xy = np.linalg.norm(c_pos[2][:2] - c_pos[1][:2])
            dist_z = c_pos[2][2] - c_pos[1][2]
            if dist_xy < 0.05 and 0.045 < dist_z < 0.06 and gripper_open and is_stable and is_lifted:
                reward = 1.0
                self.final_success = True
                self.final_hold_counter = 0

        return self._get_obs(), reward, done, False, {}

    def _add_table_geometry(self):
        mins, maxs = _get_bounds_after_rotation(self.table_mesh_path, self.table_scale, self.table_rot)
        pos_x = float(-mins[0] - self.table_margin_x)
        pos_y = float(-mins[1] - self.table_margin_y)
        pos_z = float(self.table_ground_clear - mins[2])
        x0, x1 = mins[0] + pos_x, maxs[0] + pos_x
        y0, y1 = mins[1] + pos_y, maxs[1] + pos_y
        z_top = maxs[2] + pos_z
        self.table_top_z = float(z_top)
        self.table_bounds = {"x": (float(x0), float(x1)), "y": (float(y0), float(y1)), "z_bottom": float(mins[2]+pos_z)}
        phys_thick = 0.02
        self.scene.add_entity(
            gs.morphs.Box(pos=((x0+x1)/2, (y0+y1)/2, z_top-phys_thick/2), size=(x1-x0, y1-y0, phys_thick), fixed=True),
            surface=gs.surfaces.Default(color=(1,1,1,0))
        )
        if self.table_mesh_path:
            self.scene.add_entity(
                gs.morphs.Mesh(file=self.table_mesh_path, pos=(pos_x, pos_y, pos_z), quat=self.table_rot, scale=self.table_scale, fixed=True, collision=False),
                surface=gs.surfaces.Default(color=(0.92, 0.92, 0.92, 1.0))
            )
        else:
             self.scene.add_entity(
                gs.morphs.Box(pos=((x0+x1)/2, (y0+y1)/2, (z_top-phys_thick)/2), size=(x1-x0, y1-y0, z_top), fixed=True),
                surface=gs.surfaces.Default(color=(0.9, 0.9, 0.9, 1.0))
            )

    def _configure_workspace(self, workspace_center_override):
        x0, x1 = self.table_bounds["x"]
        y0, y1 = self.table_bounds["y"]
        
        # New center X=0.4, Y=0.07 (Shifted +2cm Y)
        if workspace_center_override is None:
            default_center = np.array([0.4, 0.07], dtype=np.float32)
        else:
            default_center = np.array(workspace_center_override, dtype=np.float32)
            
        def clamp_xy(vec):
            return np.array([np.clip(vec[0], x0, x1), np.clip(vec[1], y0, y1)], dtype=np.float32)

        self.workspace_center = clamp_xy(default_center)
        # Recalculate bin based on new center
        bin_center = self.workspace_center + self.bin_offset
        self.bin_pos = np.concatenate([clamp_xy(bin_center), np.array([self.table_top_z + 0.01], dtype=np.float32)])