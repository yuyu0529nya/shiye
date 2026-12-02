"""Qilin backend online package."""

from importlib import import_module

__all__ = [
	"SceneServingState",
	"ServingAppState",
	"SearchServingState",
	"OnlineScenePipeline",
	"OnlineRuntime",
	"OnlineRuntimeRegistry",
]


def __getattr__(name: str):
	if name in __all__:
		return getattr(import_module(".pipeline", __name__), name)
	raise AttributeError(f"{__name__!r} has no attribute {name!r}")
