"""FastAPI route modules."""

from ecommerce_customer_agent.api.routes.chat import router as chat_router
from ecommerce_customer_agent.api.routes.conversations import router as conversations_router
from ecommerce_customer_agent.api.routes.demo_auth import router as demo_auth_router
from ecommerce_customer_agent.api.routes.health import router as health_router
from ecommerce_customer_agent.api.routes.orders import router as orders_router

__all__ = [
    "chat_router",
    "conversations_router",
    "demo_auth_router",
    "health_router",
    "orders_router",
]
