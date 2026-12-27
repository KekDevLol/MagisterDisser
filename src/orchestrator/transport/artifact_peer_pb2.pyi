from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Hello(_message.Message):
    __slots__ = ("version",)
    VERSION_FIELD_NUMBER: _ClassVar[int]
    version: int
    def __init__(self, version: _Optional[int] = ...) -> None: ...

class Field(_message.Message):
    __slots__ = ("name", "value")
    NAME_FIELD_NUMBER: _ClassVar[int]
    VALUE_FIELD_NUMBER: _ClassVar[int]
    name: str
    value: str
    def __init__(self, name: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...

class Reference(_message.Message):
    __slots__ = ("artifact_id", "revision")
    ARTIFACT_ID_FIELD_NUMBER: _ClassVar[int]
    REVISION_FIELD_NUMBER: _ClassVar[int]
    artifact_id: str
    revision: str
    def __init__(self, artifact_id: _Optional[str] = ..., revision: _Optional[str] = ...) -> None: ...

class Put(_message.Message):
    __slots__ = ("artifact_id", "run_id", "node_id", "fields")
    ARTIFACT_ID_FIELD_NUMBER: _ClassVar[int]
    RUN_ID_FIELD_NUMBER: _ClassVar[int]
    NODE_ID_FIELD_NUMBER: _ClassVar[int]
    FIELDS_FIELD_NUMBER: _ClassVar[int]
    artifact_id: str
    run_id: str
    node_id: str
    fields: _containers.RepeatedCompositeFieldContainer[Field]
    def __init__(self, artifact_id: _Optional[str] = ..., run_id: _Optional[str] = ..., node_id: _Optional[str] = ..., fields: _Optional[_Iterable[_Union[Field, _Mapping]]] = ...) -> None: ...

class Read(_message.Message):
    __slots__ = ("reference", "fields")
    REFERENCE_FIELD_NUMBER: _ClassVar[int]
    FIELDS_FIELD_NUMBER: _ClassVar[int]
    reference: Reference
    fields: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, reference: _Optional[_Union[Reference, _Mapping]] = ..., fields: _Optional[_Iterable[str]] = ...) -> None: ...

class Release(_message.Message):
    __slots__ = ("reference",)
    REFERENCE_FIELD_NUMBER: _ClassVar[int]
    reference: Reference
    def __init__(self, reference: _Optional[_Union[Reference, _Mapping]] = ...) -> None: ...

class Request(_message.Message):
    __slots__ = ("hello", "put", "read", "release")
    HELLO_FIELD_NUMBER: _ClassVar[int]
    PUT_FIELD_NUMBER: _ClassVar[int]
    READ_FIELD_NUMBER: _ClassVar[int]
    RELEASE_FIELD_NUMBER: _ClassVar[int]
    hello: Hello
    put: Put
    read: Read
    release: Release
    def __init__(self, hello: _Optional[_Union[Hello, _Mapping]] = ..., put: _Optional[_Union[Put, _Mapping]] = ..., read: _Optional[_Union[Read, _Mapping]] = ..., release: _Optional[_Union[Release, _Mapping]] = ...) -> None: ...

class Limits(_message.Message):
    __slots__ = ("version", "max_artifact_bytes", "lease_seconds")
    VERSION_FIELD_NUMBER: _ClassVar[int]
    MAX_ARTIFACT_BYTES_FIELD_NUMBER: _ClassVar[int]
    LEASE_SECONDS_FIELD_NUMBER: _ClassVar[int]
    version: int
    max_artifact_bytes: int
    lease_seconds: int
    def __init__(self, version: _Optional[int] = ..., max_artifact_bytes: _Optional[int] = ..., lease_seconds: _Optional[int] = ...) -> None: ...

class Projection(_message.Message):
    __slots__ = ("fields",)
    FIELDS_FIELD_NUMBER: _ClassVar[int]
    fields: _containers.RepeatedCompositeFieldContainer[Field]
    def __init__(self, fields: _Optional[_Iterable[_Union[Field, _Mapping]]] = ...) -> None: ...

class Released(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class Reply(_message.Message):
    __slots__ = ("limits", "reference", "projection", "released")
    LIMITS_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_FIELD_NUMBER: _ClassVar[int]
    PROJECTION_FIELD_NUMBER: _ClassVar[int]
    RELEASED_FIELD_NUMBER: _ClassVar[int]
    limits: Limits
    reference: Reference
    projection: Projection
    released: Released
    def __init__(self, limits: _Optional[_Union[Limits, _Mapping]] = ..., reference: _Optional[_Union[Reference, _Mapping]] = ..., projection: _Optional[_Union[Projection, _Mapping]] = ..., released: _Optional[_Union[Released, _Mapping]] = ...) -> None: ...
