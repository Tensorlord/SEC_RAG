"""Exception identities shared across entry points."""


class ConfigurationError(ValueError):
    """Missing or invalid application configuration.

    The only configuration exception: the application contract maps it to
    ``configuration_error`` (exit code 3) wherever it is raised.
    """


class CompanyDirectoryUnavailable(RuntimeError):
    """The company directory has no catalog to answer from and could not download one."""
