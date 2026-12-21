"""Build script for any-gram and its C++17 extension.

Requires only a standard C++17 compiler (GCC, Clang, or MSVC) at build time.
"""

from pathlib import Path
import sys
import sysconfig
from setuptools import Extension, setup

if sys.platform == 'win32':
    extra_compile_args = ['/O2', '/std:c++17', '/EHsc']
    extra_link_args = []
else:
    extra_compile_args = ['-O3', '-std=c++17', '-pthread']
    extra_link_args = ['-pthread']

README = (Path(__file__).resolve().parent / 'README_en.md').read_text(encoding='utf-8')

# Only module initialization uses the Python C API; ctypes calls the engine directly.
abi3 = sys.implementation.name == 'cpython' and not sysconfig.get_config_var('Py_GIL_DISABLED')
macros = [('AG_PYTHON_EXT', '1')]
if abi3:
    macros.append(('Py_LIMITED_API', '0x03080000'))

setup(
    name='any-gram',
    version='0.2.0',
    python_requires='>=3.8',
    options={'bdist_wheel': {'py_limited_api': 'cp38'}} if abi3 else {},
    description='Any-order Modified Kneser-Ney language models (orders 1..infinity)',
    long_description=README,
    long_description_content_type='text/markdown',
    license='Apache License 2.0',
    url='https://github.com/bojone/any-gram',
    project_urls={
        'Homepage': 'https://github.com/bojone/any-gram',
        'Repository': 'https://github.com/bojone/any-gram',
        'Documentation': 'https://github.com/bojone/any-gram/blob/main/docs/guide_en.md',
        'Bug Tracker': 'https://github.com/bojone/any-gram/issues',
    },
    author='bojone',
    author_email='bojone@spaces.ac.cn',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: C++',
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Text Processing :: Linguistic',
    ],
    install_requires=['numpy'],
    packages=['any_gram'],
    ext_modules=[
        Extension(
            'any_gram._core',
            sources=['any_gram/_core.cpp'],
            language='c++',
            define_macros=macros,
            py_limited_api=abi3,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )
    ],
    package_data={'any_gram': ['*.cpp']},
    include_package_data=True,
)
