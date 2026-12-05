// Paquet three.js du site (three 0.187, MIT) : cœur + modules d'exemples utilisés par site/js/.
// Construire : npm i esbuild three@0.187.0 && npx esbuild entree.js --bundle --minify --format=iife --outfile=three.min.js
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { Line2 } from 'three/examples/jsm/lines/Line2.js';
import { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
import { LineGeometry } from 'three/examples/jsm/lines/LineGeometry.js';
import * as BufferGeometryUtils from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
window.THREE = Object.assign({}, THREE, { OrbitControls, GLTFLoader, HDRLoader, MeshoptDecoder, RoomEnvironment, Line2, LineMaterial, LineGeometry,
  BufferGeometryUtils, EffectComposer, RenderPass, GTAOPass, OutputPass });
