from __future__ import annotations

import unittest

from terentiy_server.domain.types import (
    AgentCommandStatus,
    can_transition_command,
    command_status,
)


class CommandStatusContractTests(unittest.TestCase):
    def test_pending_command_can_be_delivered_or_acknowledged(self) -> None:
        self.assertTrue(can_transition_command(AgentCommandStatus.PENDING, AgentCommandStatus.DELIVERED))
        self.assertTrue(can_transition_command("pending", AgentCommandStatus.COMPLETED))
        self.assertTrue(can_transition_command("pending", AgentCommandStatus.FAILED))

    def test_delivered_command_can_only_reach_terminal_status(self) -> None:
        self.assertTrue(can_transition_command(AgentCommandStatus.DELIVERED, AgentCommandStatus.COMPLETED))
        self.assertFalse(can_transition_command(AgentCommandStatus.DELIVERED, AgentCommandStatus.PENDING))
        self.assertFalse(can_transition_command(AgentCommandStatus.COMPLETED, AgentCommandStatus.FAILED))

    def test_unknown_persisted_status_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            command_status("unknown")
