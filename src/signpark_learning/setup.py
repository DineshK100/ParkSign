from setuptools import setup

package_name = 'signpark_learning'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='RL parking policy (SAC + HER) trained in a 2D environment.',
    license='MIT',
    entry_points={'console_scripts': [
        'train = signpark_learning.train:main',
        'evaluate = signpark_learning.evaluate:main',
        'check_lidar = signpark_learning.check_lidar:main',
        'rl_node = signpark_learning.rl_node:main',
    ]},
)
