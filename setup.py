from setuptools import setup , find_packages
from typing import List

HYPEN_DOT_E = '-e .'

def get_requirements(file_path: str) -> List[str]:
    requirements = []
    with open(file_path) as file_obj:
        requirements = file_obj.readlines()
        requirements = [i.replace('\n','') for i in requirements]
        if HYPEN_DOT_E in requirements:
            requirements.remove(HYPEN_DOT_E)
    return requirements
setup(
    name= 'CUSTOMER CHURN PREDICTION',
    version='0.0.4',
    author= 'GHANSHYAM',
    author_email='ghanshyampatil2002@gmail.com',
    packages=find_packages(),
    install_requires = get_requirements('requirements.txt')
)