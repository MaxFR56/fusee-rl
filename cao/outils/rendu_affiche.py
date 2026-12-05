"""Rendu Cycles (GPU OptiX) d'un GLB de la CAO (images fixes : affiche, images d'attente des vidéos du site).
  blender -b -P cao/outils/rendu_affiche.py -- modele.glb sortie.jpg [azimut_deg] [elevation_deg] [fond: sombre|clair]
"""
import bpy, sys, math, mathutils
a = sys.argv[sys.argv.index('--') + 1:]
src, out = a[0], a[1]
az = math.radians(float(a[2]) if len(a) > 2 else 35); el = math.radians(float(a[3]) if len(a) > 3 else 18)
fond = a[4] if len(a) > 4 else 'sombre'
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
pts = [o.matrix_world @ mathutils.Vector(c) for o in objs for c in o.bound_box]
mn = mathutils.Vector([min(p[i] for p in pts) for i in range(3)]); mx = mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
c = (mn + mx) / 2; r = (mx - mn).length / 2
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
try:
    pr = bpy.context.preferences.addons['cycles'].preferences
    pr.compute_device_type = 'OPTIX'
    for d in pr.get_devices_for_type('OPTIX'): d.use = True   # pas get_devices() : la sonde oneAPI plante sur cette machine
    sc.cycles.device = 'GPU'
except Exception as e:
    print('GPU indisponible :', e)
sc.cycles.samples = 160; sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = 1280, 720
sc.render.image_settings.file_format = 'JPEG'; sc.render.image_settings.quality = 86
sc.view_settings.view_transform = 'AgX' if 'AgX' in [x.identifier for x in bpy.types.ColorManagedViewSettings.bl_rna.properties['view_transform'].enum_items] else 'Filmic'
w = bpy.data.worlds.new('fond'); sc.world = w; w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')
bg.inputs[0].default_value = (0.07, 0.09, 0.16, 1) if fond == 'sombre' else (0.85, 0.88, 0.92, 1)
bg.inputs[1].default_value = 0.6
# sol qui reçoit les ombres
bpy.ops.mesh.primitive_plane_add(size=r * 400, location=(c.x, c.y, mn.z))
sol = bpy.context.object; m = bpy.data.materials.new('sol'); m.use_nodes = True
b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
b.inputs[0].default_value = (0.12, 0.14, 0.22, 1) if fond == 'sombre' else (0.8, 0.83, 0.87, 1); b.inputs['Roughness'].default_value = 0.8
sol.data.materials.append(m)
def lampe(nom, e, pos, taille, coul=(1, 1, 1)):
    d = bpy.data.lights.new(nom, 'AREA'); d.energy = e; d.size = taille; d.color = coul
    o = bpy.data.objects.new(nom, d); sc.collection.objects.link(o); o.location = pos
    o.rotation_euler = (c - mathutils.Vector(pos)).to_track_quat('-Z', 'Y').to_euler()
lampe('cle', 900 * r * r, c + mathutils.Vector((r * 3, -r * 3, r * 4)), r * 3, (1, 0.93, 0.85))
lampe('rempl', 300 * r * r, c + mathutils.Vector((-r * 4, -r * 1, r * 2)), r * 4, (0.8, 0.86, 1))
lampe('contre', 500 * r * r, c + mathutils.Vector((0, r * 4, r * 3)), r * 3)
cam = bpy.data.cameras.new('cam'); cam.lens = 50
co = bpy.data.objects.new('cam', cam); sc.collection.objects.link(co); sc.camera = co
d = r / math.sin(math.radians(11)) * 1.08
co.location = c + mathutils.Vector((d * math.cos(el) * math.sin(az), -d * math.cos(el) * math.cos(az), d * math.sin(el)))
co.rotation_euler = (c - co.location).to_track_quat('-Z', 'Y').to_euler()
sc.render.filepath = out
bpy.ops.render.render(write_still=True)
