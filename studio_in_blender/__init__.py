"""Studio in Blender: Roblox Studio's rendering of its default new place, live in Blender's viewport.

Pick "Studio Preview", the fifth shading option (Z pie, the viewport header, Ctrl+Alt+R or
View > Roblox Studio Preview); any of the other four shading options leaves it. A model facing Blender's
front (-Y) faces Studio's front (-Z), so Blender's Front view is Studio's Front view; 1 Blender unit = 1 stud.
"""
from . import engine, props, ui


def register():
    props.register()
    engine.register()
    ui.register()


def unregister():
    ui.unregister()
    engine.unregister()
    props.unregister()
