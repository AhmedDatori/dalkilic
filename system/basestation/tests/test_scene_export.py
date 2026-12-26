"""Verify texture budgeting and section splitting preserve imported geometry."""
import importlib.util,io,json,struct,subprocess,sys,tempfile,unittest
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
def read(path):
    data=path.read_bytes();n=struct.unpack_from('<I',data,12)[0]
    return json.loads(data[20:20+n]),data[28+n:]
def write(path,doc,binary):
    encoded=json.dumps(doc).encode();encoded+=b' '*((-len(encoded))%4)
    binary+=b'\0'*((-len(binary))%4)
    path.write_bytes(struct.pack('<III',0x46546c67,2,28+len(encoded)+len(binary))+struct.pack('<I4s',len(encoded),b'JSON')+encoded+struct.pack('<I4s',len(binary),b'BIN\0')+binary)
class SceneExportTests(unittest.TestCase):
    def test_budget_and_split_keep_vertex_uv_index_buffers_and_transform(self):
        spec=importlib.util.spec_from_file_location('mesh_prepare',ROOT/'environment/scripts/prepare_gltf_meshes.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'fixture.glb';geometry=struct.pack('<12f',*range(12))
            out=io.BytesIO();Image.new('RGB',(32,16),(123,87,55)).save(out,format='PNG');png=out.getvalue()
            doc=dict(buffers=[dict(byteLength=len(geometry)+len(png))],bufferViews=[dict(buffer=0,byteLength=len(geometry)),dict(buffer=0,byteOffset=len(geometry),byteLength=len(png))],images=[dict(bufferView=1,mimeType='image/png')],accessors=[dict(bufferView=0,componentType=5126,count=4,type='VEC3')],materials=[dict(name='tree_leaves',alphaMode='BLEND')]*65,meshes=[dict(name='test',primitives=[dict(attributes=dict(POSITION=0),material=i)for i in range(65)])],nodes=[dict(mesh=0,translation=[1,2,3],scale=[2,2,2])],scenes=[dict(nodes=[0])],scene=0)
            write(path,doc,geometry+png)
            subprocess.run([sys.executable,str(ROOT/'environment/scripts/budget_gltf_textures.py'),folder,'--size','8'],check=True,capture_output=True)
            budget,binary=read(path);self.assertEqual(binary[:len(geometry)],geometry)
            view=budget['bufferViews'][1];image=Image.open(io.BytesIO(binary[view['byteOffset']:view['byteOffset']+view['byteLength']]))
            self.assertEqual(image.size,(8,4));self.assertEqual(view['byteOffset']%4,0)
            module.prepare(path);prepared,new_binary=read(path)
            self.assertEqual(new_binary,binary);self.assertEqual(prepared['accessors'],doc['accessors'])
            self.assertEqual([len(m['primitives'])for m in prepared['meshes']],[32,32,1])
            self.assertEqual(prepared['nodes'][0]['translation'],[1,2,3]);self.assertNotIn('mesh',prepared['nodes'][0])
            self.assertEqual(len(prepared['nodes'][0]['children']),3)
            self.assertTrue(all(m['alphaMode']=='MASK'for m in prepared['materials']))
