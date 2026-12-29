#include "app/auto_aim/armor_geometry.hpp"
#include <iostream>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("Expected config path");
        auto config = app::auto_aim::load_auto_aim_config(argv[1]).calibration;
        config.R_gimbal2imubody.setIdentity();
        config.R_camera2gimbal << 0, 0, 1, -1, 0, 0, 0, -1, 0;
        config.t_camera2gimbal = {.22, 0, .035};
        config.camera_matrix << 772.9469, 0, 320, 0, 772.9469, 240, 0, 0, 1;
        double maximum = 0;
        int samples = 0;
        for (bool distorted : {false, true}) {
            config.distort_coeffs << -.1, .03, .001, -.002, .01;
            if (!distorted)
                config.distort_coeffs.setZero();
            app::auto_aim::ArmorGeometry geometry(config, CV_PI / 3);
            cv::Mat intrinsic, distortion;
            cv::eigen2cv(config.camera_matrix, intrinsic);
            cv::eigen2cv(config.distort_coeffs, distortion);
            for (double yaw : {-2.9, 0., 2.9}) {
                for (double pitch : {-.4, 0., .4}) {
                    for (double roll : {-.2, .2}) {
                        const Eigen::Matrix3d rotation =
                            (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
                             Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
                             Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()))
                                .toRotationMatrix();
                        geometry.set_R_gimbal2world(Eigen::Quaterniond(rotation));
                        const Eigen::Matrix3d world_to_camera =
                            config.R_camera2gimbal.transpose() * rotation.transpose();
                        for (double depth : {1., 3., 12.}) {
                            const Eigen::Vector3d position =
                                rotation *
                                (config.t_camera2gimbal +
                                 config.R_camera2gimbal * Eigen::Vector3d(.2, -.1, depth));
                            const Eigen::Vector3d translation =
                                world_to_camera * position -
                                config.R_camera2gimbal.transpose() * config.t_camera2gimbal;
                            for (double slant : {-1.4, -.7, 0., .7, 1.4}) {
                                const double heading = yaw + slant;
                                const Eigen::Matrix3d armor_rotation =
                                    (Eigen::AngleAxisd(heading, Eigen::Vector3d::UnitZ()) *
                                     Eigen::AngleAxisd(CV_PI / 12, Eigen::Vector3d::UnitY()))
                                        .toRotationMatrix();
                                cv::Mat matrix, rvec;
                                cv::eigen2cv(Eigen::Matrix3d(world_to_camera * armor_rotation),
                                             matrix);
                                cv::Rodrigues(matrix, rvec);
                                for (auto type : {app::auto_aim::ArmorType::small,
                                                  app::auto_aim::ArmorType::big}) {
                                    const double width =
                                        type == app::auto_aim::ArmorType::big ? .230 : .135;
                                    const std::vector<cv::Point3f> object{
                                        {0, float(width / 2), .028f},
                                        {0, float(-width / 2), .028f},
                                        {0, float(-width / 2), -.028f},
                                        {0, float(width / 2), -.028f}};
                                    std::vector<cv::Point2f> expected;
                                    cv::projectPoints(object, rvec,
                                                      cv::Vec3d(translation.x(), translation.y(),
                                                                translation.z()),
                                                      intrinsic, distortion, expected);
                                    const auto actual =
                                        geometry.reproject_armor(position, heading, type);
                                    for (int i = 0; i < 4; ++i) {
                                        const double error = cv::norm(actual[i] - expected[i]);
                                        maximum = std::max(maximum, error);
                                        if (error > 2e-4)
                                            throw std::runtime_error(
                                                "Projection differs from OpenCV");
                                    }
                                    ++samples;
                                }
                            }
                        }
                    }
                }
            }
        }
        std::cout << "PASS " << samples << " projections, max pixel difference " << maximum << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
