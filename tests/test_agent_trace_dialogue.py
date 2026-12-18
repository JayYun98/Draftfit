"""The second question must see the previous exchange, never another run."""

import unittest
from types import SimpleNamespace
from urllib.parse import urlsplit

from draftfit.agent_traces.engine import Generation, model_input
from draftfit.agent_traces.replies import Answer
from tests.test_agent_trace_serving import RUN, post, running


class DialogueTest(unittest.TestCase):
    def test_stateless_turns_replay_only_the_previous_user_and_assistant(self):
        from draftfit.agent_traces.dialogue import forwarded_turn

        for client, field, path in (
            ("hermes", "messages", "/v1/chat/completions"),
            ("codex", "input", "/v1/responses"),
        ):
            calls = []

            def generated(client, request, **_):
                prompt = model_input(client, request)
                calls.append(prompt["messages"])
                return Generation(Answer("local", "ACK", 7, 1, True), prompt, {}, {})

            engine = SimpleNamespace(info={"model": "local"}, generate=generated)
            history = []
            with self.subTest(client=client), running(engine) as server:
                for number, question in enumerate(("remember ABC", "what is it?")):
                    address = f"http://127.0.0.1:{server.server_port}/run/{RUN}"
                    with forwarded_turn(client, address, history) as origin:
                        route = urlsplit(origin)
                        proxy = SimpleNamespace(server_port=route.port)
                        current = {
                            "model": "local",
                            "stream": bool(number),
                            field: [
                                dict(role="system", content="setup"),
                                dict(role="user", content=question),
                            ],
                        }
                        self.assertEqual(post(proxy, path, current)[0], 404)
                        self.assertEqual(
                            post(proxy, route.path + path, current)[0], 200
                        )
                        self.assertNotEqual(
                            post(proxy, route.path + path, current)[0], 200
                        )
                    self.assertEqual(len(history), 2 * (number + 1))
            self.assertEqual(len(calls), 2)
            self.assertEqual(
                calls[1],
                [
                    *calls[0],
                    dict(role="assistant", content="ACK"),
                    dict(role="user", content="what is it?"),
                ],
            )

    def test_incomplete_response_stops_even_unrecorded_chat(self):
        from draftfit.agent_traces.clients import _completed

        def generate(client, request, **_):
            return Generation(
                Answer("local", "cut", 7, 1, False),
                model_input(client, request),
                {},
                {},
            )

        engine = SimpleNamespace(info={"model": "local"}, generate=generate)
        with running(engine) as server:
            args = SimpleNamespace(
                port=server.server_port, capture_session=None, read_file=None
            )
            query = dict(model="local", messages=[dict(role="user", content="first")])
            self.assertEqual(
                post(server, f"/run/{RUN}/v1/chat/completions", query)[0], 200
            )
            with self.assertRaisesRegex(ValueError, "token budget"):
                _completed(args, RUN)

    def test_failed_or_ambiguous_turn_is_not_used_as_context(self):
        from draftfit.agent_traces.dialogue import forwarded_turn

        def incomplete(client, request, **_):
            return Generation(
                Answer("local", "cut", 7, 1, False),
                model_input(client, request),
                {},
                {},
            )

        engine = SimpleNamespace(info={"model": "local"}, generate=incomplete)
        history = []
        with running(engine) as server:
            address = f"http://127.0.0.1:{server.server_port}/run/{RUN}"
            for messages in (
                [dict(role="user", content="first")],
                [
                    dict(role="user", content="first"),
                    dict(role="assistant", content="old"),
                    dict(role="user", content="next"),
                ],
            ):
                with self.subTest(messages=messages), self.assertRaises(ValueError):
                    with forwarded_turn("hermes", address, history) as origin:
                        route = urlsplit(origin)
                        proxy = SimpleNamespace(server_port=route.port)
                        body = dict(model="local", messages=messages)
                        self.assertNotEqual(
                            post(proxy, route.path + "/v1/chat/completions", body)[0],
                            200,
                        )
                self.assertEqual(history, [])
