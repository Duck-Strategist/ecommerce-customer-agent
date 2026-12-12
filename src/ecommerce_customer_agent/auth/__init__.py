"""Authentication, authorization, and restricted-field encryption."""

from ecommerce_customer_agent.auth.crypto import AddressCipher, AddressCipherError
from ecommerce_customer_agent.auth.dependencies import (
    get_current_principal,
    require_customer,
    require_reviewer,
    require_role,
)
from ecommerce_customer_agent.auth.models import (
    DemoPersonaPublic,
    DemoSessionRequest,
    DemoSessionResponse,
    Principal,
    Role,
)
from ecommerce_customer_agent.auth.personas import (
    DEMO_PERSONAS,
    DemoPersonaDefinition,
    get_customer_personas,
    get_persona,
    list_public_personas,
)
from ecommerce_customer_agent.auth.tokens import (
    IssuedToken,
    TokenError,
    issue_demo_token,
    verify_access_token,
)

__all__ = [
    "DEMO_PERSONAS",
    "AddressCipher",
    "AddressCipherError",
    "DemoPersonaDefinition",
    "DemoPersonaPublic",
    "DemoSessionRequest",
    "DemoSessionResponse",
    "IssuedToken",
    "Principal",
    "Role",
    "TokenError",
    "get_current_principal",
    "get_customer_personas",
    "get_persona",
    "issue_demo_token",
    "list_public_personas",
    "require_customer",
    "require_reviewer",
    "require_role",
    "verify_access_token",
]
