"""Server-side allowlist of synthetic demo customers and preset reviewer."""

from __future__ import annotations

from dataclasses import dataclass

from ecommerce_customer_agent.auth.models import CustomerTier, DemoPersonaPublic, Role
from ecommerce_customer_agent.observability.masking import mask_address


@dataclass(frozen=True, slots=True)
class DemoPersonaDefinition:
    """Immutable server-side definition of an allowlisted demo identity."""

    persona_id: str
    user_id: str
    display_name: str
    role: Role
    scope: str
    description: str
    tier: CustomerTier | None = None
    seed_default_address: str | None = None

    def to_public(self) -> DemoPersonaPublic:
        """Return a sanitized public representation with masked address only."""
        masked = (
            mask_address(self.seed_default_address)
            if self.seed_default_address is not None
            else None
        )
        return DemoPersonaPublic(
            persona_id=self.persona_id,
            user_id=self.user_id,
            display_name=self.display_name,
            role=self.role,
            tier=self.tier,
            scope=self.scope,
            description=self.description,
            masked_address=masked,
        )


DEMO_PERSONAS: dict[str, DemoPersonaDefinition] = {
    "customer_a": DemoPersonaDefinition(
        persona_id="customer_a",
        user_id="USER-A",
        display_name="林晓明（合成顾客A）",
        role="customer",
        tier="standard",
        scope="demo-store",
        description="普通合成顾客账号，用于演示本人订单查询与防越权隔离。",
        seed_default_address="上海市浦东新区张江高科路108号2栋601室",
    ),
    "customer_b": DemoPersonaDefinition(
        persona_id="customer_b",
        user_id="USER-B",
        display_name="陈思琪（合成顾客B）",
        role="customer",
        tier="vip",
        scope="demo-store",
        description="VIP 合成顾客账号，用于演示跨顾客归属隔离与多明细订单场景。",
        seed_default_address="北京市海淀区中关村大街66号1号楼1502室",
    ),
    "reviewer_demo": DemoPersonaDefinition(
        persona_id="reviewer_demo",
        user_id="REV-01",
        display_name="王审核（预设审核员）",
        role="reviewer",
        tier=None,
        scope="demo-store",
        description="服务端白名单预设审核员账号，授权域 demo-store。",
        seed_default_address=None,
    ),
}


def list_public_personas() -> list[DemoPersonaPublic]:
    """Return all allowlisted demo personas in sanitized form."""
    return [persona.to_public() for persona in DEMO_PERSONAS.values()]


def get_persona(persona_id: str) -> DemoPersonaDefinition | None:
    """Look up an allowlisted persona by exact ``persona_id``."""
    return DEMO_PERSONAS.get(persona_id)


def get_customer_personas() -> tuple[DemoPersonaDefinition, ...]:
    """Return synthetic customer personas that must exist in ``users``."""
    return tuple(persona for persona in DEMO_PERSONAS.values() if persona.role == "customer")
