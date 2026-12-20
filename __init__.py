"""ComfyUI front end. Heavy dependencies live in a separate worker process."""
from .project_nodes import PROJECT_NODES
from .city_nodes import CITY_NODES

NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in PROJECT_NODES + CITY_NODES}
NODE_DISPLAY_NAME_MAPPINGS = {key: cls.TITLE for key, cls in NODE_CLASS_MAPPINGS.items()}
