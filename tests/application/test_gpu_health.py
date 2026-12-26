"""Unit tests for CUDA failure classification."""

import torch

from spectro_nn.application.gpu_health import (
    CudaErrorKind,
    classify_cuda_error,
    cuda_context_healthy,
)


class TestClassifyCudaError:
    def test_out_of_memory_error_is_oom(self) -> None:
        """A real OOM stays prunable."""
        exc = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")

        assert classify_cuda_error(exc) is CudaErrorKind.OOM

    def test_cudnn_workspace_alloc_failure_is_oom(self) -> None:
        """A cuDNN workspace allocation failure is an OOM in disguise."""
        exc = RuntimeError("cuDNN error: CUDNN_STATUS_ALLOC_FAILED")

        assert classify_cuda_error(exc) is CudaErrorKind.OOM

    def test_driver_error_is_context_loss(self) -> None:
        """The fault that killed the real search must not read as an OOM."""
        exc = RuntimeError("CUDA driver error: unknown error")

        assert classify_cuda_error(exc) is CudaErrorKind.CONTEXT_LOST

    def test_allocator_internal_assert_is_context_loss(self) -> None:
        """The allocator assert seen after the fault is fatal, not a prune.

        Its message contains "CUDACachingAllocator", which a naive "cuda"
        substring test mistook for a capacity problem — the bug that let a dead
        GPU prune hundreds of trials and exit 0.
        """
        exc = RuntimeError(
            "!handles_.at(i) INTERNAL ASSERT FAILED at "
            '"/pytorch/c10/cuda/CUDACachingAllocator.cpp":427'
        )

        assert classify_cuda_error(exc) is CudaErrorKind.CONTEXT_LOST

    def test_illegal_memory_access_is_context_loss(self) -> None:
        """A sticky launch failure poisons the context for good."""
        exc = RuntimeError("CUDA error: an illegal memory access was encountered")

        assert classify_cuda_error(exc) is CudaErrorKind.CONTEXT_LOST

    def test_ordinary_runtime_error_is_unrelated(self) -> None:
        """A plain code bug must propagate, not be swallowed as a prune."""
        exc = RuntimeError("shape '[2, 3]' is invalid for input of size 5")

        assert classify_cuda_error(exc) is CudaErrorKind.UNRELATED


class TestCudaContextHealthy:
    def test_cpu_device_is_always_healthy(self) -> None:
        """There is no CUDA context to probe on CPU."""
        assert cuda_context_healthy(torch.device("cpu")) is True


class TestHostOomIsNotAGpuVerdict:
    """A host-RAM kill must not be recorded against an architecture.

    PyTorch's CPU allocator message contains "can't allocate memory", which the
    device-OOM token list matched — so a cgroup RAM kill (the failure the
    search job scripts name as recurring) was classified OOM, tagged as
    ``infeasible_oom`` against whatever architecture happened to be running,
    and fed to TPE as a PRUNED trial. The CacheDataset's host footprint scales
    with patch volume and worker count, not model width, so the architecture
    blamed is uncorrelated with the cause.
    """

    HOST_MESSAGE = (
        "[enforce fail at alloc_cpu.cpp:117] err == 0. DefaultCPUAllocator: "
        "can't allocate memory: you tried to allocate 68719476736 bytes. "
        "Error code 12 (Cannot allocate memory)"
    )

    def test_host_allocator_failure_is_host_oom(self) -> None:
        assert (
            classify_cuda_error(RuntimeError(self.HOST_MESSAGE))
            is CudaErrorKind.HOST_OOM
        )

    def test_device_oom_is_still_device_oom(self) -> None:
        assert (
            classify_cuda_error(RuntimeError("CUDA out of memory. Tried to allocate"))
            is CudaErrorKind.OOM
        )

    def test_a_dead_context_still_wins_over_both(self) -> None:
        assert (
            classify_cuda_error(
                RuntimeError("CUDA error: an illegal memory access was encountered")
            )
            is CudaErrorKind.CONTEXT_LOST
        )
