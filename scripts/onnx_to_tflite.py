"""ONNX -> TFLite for openWakeWord models (run with .venv-tf). Usage: onnx_to_tflite.py in.onnx out.tflite"""
import sys, os, tempfile
import onnx
from onnx_tf.backend import prepare
import tensorflow as tf

src, dst = sys.argv[1], sys.argv[2]
rep = prepare(onnx.load(src), device="CPU")
with tempfile.TemporaryDirectory() as d:
    rep.export_graph(os.path.join(d, "tf_model"))
    tflite = tf.lite.TFLiteConverter.from_saved_model(os.path.join(d, "tf_model")).convert()
open(dst, "wb").write(tflite)
print("wrote", dst, len(tflite), "bytes")
