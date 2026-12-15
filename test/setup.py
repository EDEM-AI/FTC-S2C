from setuptools import setup, find_packages

setup(
    name="test",
    version="0.0.1",
    packages=find_packages(),
    install_requires=[
        "pyrealsense2",
        "opencv-python",
        "pyquaternion",
        "pyspacemouse",
    ],
)
