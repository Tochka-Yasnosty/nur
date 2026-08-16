class MlServiceError(Exception):
    """Base service-level error with safe user-facing message."""

    def __init__(self, message: str, code: str = "service_error"):
        super().__init__(message)
        self.message = message
        self.code = code


class ValidationError(MlServiceError):
    def __init__(self, message: str):
        super().__init__(message=message, code="validation_error")


class FeatureDisabledError(MlServiceError):
    def __init__(self, message: str):
        super().__init__(message=message, code="feature_disabled")


class InputResolutionError(MlServiceError):
    def __init__(self, message: str):
        super().__init__(message=message, code="input_resolution_error")


class InferenceError(MlServiceError):
    def __init__(self, message: str):
        super().__init__(message=message, code="inference_error")

