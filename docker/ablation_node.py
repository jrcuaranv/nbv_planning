#!/usr/bin/env python3
"""Run the upstream NBVPlanner on chosen plants, metrics and start poses, then exit.

The planner, its loop and its evaluation are the upstream code. Only these things change:
the lists of plants and metrics come from parameters, a subset of the ten start poses can be
chosen, the node waits for the first camera images, and it ends after the last plant instead
of waiting for Ctrl-C.
"""
import importlib.util
import os
import time

import rospkg
import rospy

SCRIPT = os.path.join(rospkg.RosPack().get_path("nbv_planning"), "scripts", "nbv_planner.py")
spec = importlib.util.spec_from_file_location("nbv_planner", SCRIPT)
upstream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream)


def list_param(name, default):
    """Read a comma-separated node parameter."""
    text = rospy.get_param("/nbv_planner/" + name, default)
    return [item.strip() for item in text.split(",") if item.strip()]


class AblationPlanner(upstream.NBVPlanner):
    """Upstream planner with selectable plants, metrics and start poses."""

    def run_mapping_multiple_plants(self):
        self.plant_ids = [int(p) for p in list_param("plants", "3,4,5,6,7,8")]
        self.score_methods = list_param("methods", "OSAMCEP")
        self.pose_ids = [int(p) for p in list_param("poses", "0")]
        self.start_time = time.time()
        super().run_mapping_multiple_plants()
        rospy.signal_shutdown("all plants done")

    def octomap_warmap(self):
        # The README starts Gazebo by hand first; here everything starts together, so wait for it.
        while self.cv_image is None or self.cv_depth_image is None or self.gt_pose_w_camlink is None:
            if rospy.is_shutdown():
                raise rospy.ROSInterruptException("no camera images")
            time.sleep(0.5)
        super().octomap_warmap()

    def gen_cam_poses(self, *args, **kwargs):
        links, frames = super().gen_cam_poses(*args, **kwargs)
        # Only the grid of start poses has 5 x 2 samples.
        if (kwargs.get("theta_n_grid"), kwargs.get("phi_n_grid")) == (5, 2):
            links = [links[i] for i in self.pose_ids]
            frames = [frames[i] for i in self.pose_ids]
        return links, frames

    def evaluation(self):
        # Upstream numbers the poses it received; use the original pose number in file names.
        index = self.initial_pose_id
        self.initial_pose_id = self.pose_ids[index]
        super().evaluation()
        print("[progress] %6.0f s plant %d pose %d %s view %d entropy %.1f coverage %.3f clusters %d" % (
            time.time() - self.start_time, self.plant_id, self.initial_pose_id, self.score_method,
            len(self.entropy) - 1, self.entropy[-1], self.surface_coverage[-1], len(self.sem_centroids)))
        self.initial_pose_id = index


if __name__ == "__main__":
    try:
        AblationPlanner()
    except rospy.ROSInterruptException:
        pass
