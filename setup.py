import sys
import sysconfig

from setuptools import Extension, setup

abi3 = sys.implementation.name == 'cpython' and not sysconfig.get_config_var('Py_GIL_DISABLED')
macros = [('AG_PYTHON_EXT', '1')]
if abi3:
    macros.append(('Py_LIMITED_API', '0x03080000'))

if sys.platform == 'win32':
    compile_args = ['/O2', '/std:c++17', '/permissive-', '/Zc:lambda', '/EHsc', '/bigobj', '/utf-8']
    link_args = []
else:
    compile_args = ['-std=c++17', '-O3', '-g0', '-fno-math-errno', '-fno-trapping-math', '-pthread', '-fvisibility=hidden', '-fvisibility-inlines-hidden']
    link_args = ['-pthread']

setup(
    ext_modules=[Extension(
        'any_gram._core',
        sources=['any_gram/_core.cpp'],
        language='c++',
        define_macros=macros,
        py_limited_api=abi3,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
    )],
    options={'bdist_wheel': {'py_limited_api': 'cp38'}} if abi3 else {},
)
