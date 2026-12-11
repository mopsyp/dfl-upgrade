import onnx
import onnxruntime as rt
from io import BytesIO
from .device import ORTDeviceInfo


def InferenceSession_with_device(onnx_model_or_path, device_info : ORTDeviceInfo):
    """
    Construct onnxruntime.InferenceSession with this Device.

     device_info     ORTDeviceInfo

    can raise Exception
    """

    if isinstance(onnx_model_or_path, onnx.ModelProto):
        b = BytesIO()
        onnx.save(onnx_model_or_path, b)
        onnx_model_or_path = b.getvalue()

    device_ep = device_info.get_execution_provider()
    if device_ep not in rt.get_available_providers():
        raise Exception(f'{device_ep} is not avaiable in onnxruntime')

    ep_flags = {}
    if device_ep in ['CUDAExecutionProvider','DmlExecutionProvider']:
        ep_flags['device_id'] = device_info.get_index()

    if device_ep == 'CUDAExecutionProvider':
        # [dfl_upgrade] let cuDNN pick the fastest conv algorithms and use as much workspace as it needs
        ep_flags['cudnn_conv_algo_search'] = 'EXHAUSTIVE'
        ep_flags['cudnn_conv_use_max_workspace'] = '1'
        ep_flags['do_copy_in_default_stream'] = '1'

    sess_options = rt.SessionOptions()
    sess_options.log_severity_level = 4
    sess_options.log_verbosity_level = -1
    sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
    if device_ep == 'DmlExecutionProvider':
        sess_options.enable_mem_pattern = False
        sess_options.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL

    providers = [ (device_ep, ep_flags) ]
    if device_ep != 'CPUExecutionProvider':
        # fallback for ops the GPU provider does not support
        providers.append('CPUExecutionProvider')

    sess = rt.InferenceSession(onnx_model_or_path, providers=providers, sess_options=sess_options)
    return sess
