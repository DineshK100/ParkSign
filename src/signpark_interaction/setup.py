from setuptools import setup

package_name = 'signpark_interaction'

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
    description='Typed parking commands: a local LLM picks the spot, the park action parks.',
    license='MIT',
    entry_points={'console_scripts': [
        'chat = signpark_interaction.chat_ui:main',
        'eval_commands = signpark_interaction.eval_commands:main',
    ]},
)
