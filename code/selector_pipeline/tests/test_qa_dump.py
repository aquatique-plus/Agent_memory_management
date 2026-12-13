"""The QA dump records which memories the answer agent was shown."""
import glob, json, os, tempfile, unittest
from unittest import mock

from verl.rema_trainer.memory.memory_core.memory import Memory
from verl.workers.reward_manager import rema


class TestQADump(unittest.TestCase):
    def test_retrieved_ids_in_dump(self):
        memory = Memory()
        memory.insert_memory_item({"speaker": "A", "content": "A likes tea", "dia_ids": ["D1:1"], "session_id": 1,
                                   "session_time": "1 May 2023", "sample_id": "conv-1"}) if hasattr(memory, "insert_memory_item") else None
        qa = [{"question": "What does A like?", "answer": "tea", "evidence": ["D1:1"], "category": 4}]
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"REMA_DUMP_QA": "1", "REMA_QA_DUMP_DIR": d, "REMA_RUN_NAME": "t",
                                             "REMA_QA_DUMP_SPLITS": "test"}), \
                mock.patch.object(rema.MemoryManager, "get_snapshot", return_value=memory), \
                mock.patch.object(rema, "generate_qa_prompt", return_value=("prompt", ["D1:1"], [])), \
                mock.patch.object(rema, "answer_with_llm", return_value="<answer>tea</answer>"):
            rema.locomo_score(qa, conv_id="conv-1", chunk_id=1, speakers=["A", "B"], epoch=0, split="test",
                              index=0, session_time="1 May 2023", session_id=1, session_evidences=["D1:1"], cumulative_session_tokens=100)
            [f] = glob.glob(f"{d}/t/test/step_unknown/*.jsonl")
            rec = json.loads(open(f).readline())
        self.assertEqual(rec["retrieved_dia_ids"], {"speaker_1": ["D1:1"], "speaker_2": []})
        self.assertEqual(rec["predicted_answer"], "tea")


if __name__ == "__main__":
    unittest.main()
