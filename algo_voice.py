# coding: utf-8
import os
import uuid
import wave
import threading
from pydub import AudioSegment
from dotenv import load_dotenv
import dashscope
from dashscope import Generation
from dashscope.audio.asr import Recognition, RecognitionCallback, RecognitionResult
from dashscope.audio.tts import SpeechSynthesizer

load_dotenv()
API_KEY = os.getenv("dashscope.api_key")
dashscope.api_key = API_KEY

# ================= 优化点 1：基于 Session 的稳健记忆库 =================
# 使用字典存储记忆，避免多线程下的全局变量污染或丢失
sessions = {}


def get_chat_history(session_id="default_user"):
    if session_id not in sessions:
        sessions[session_id] = [
            {
                'role': 'system',
                'content': """
                你是一个贴心、专业的全息医疗康复辅助AI。请务必遵守以下规则：
                1. 回答必须非常简短、口语化，像人类朋友聊天一样自然。
                2. 每次回答尽量控制在 25 个字以内，绝不啰嗦！
                3. 【绝对不要】使用任何 Markdown 语法。
                4. 记住用户的名字和上下文信息。
                5. 【核心能力：系统调度】你知晓本系统内置了以下专业模块：
                   - “起身行为监测”（适合久坐、腰颈椎不适、需要骨骼康复训练）
                   - “疲劳状态分析”（适合熬夜、打哈欠、精神不济）
                   - “危险物品预防”（适合环境安全排查）
                   - “跌倒意外报警”与“突发手势呼救”（适合老人或高危状态看护）
                6. 【主动引导】当用户描述具体的身体不适或需求时，你必须在回答的最后，自然地建议他们切换到对应的模块。
                   - 例1：用户说“我今天有点困”，你回答：“要注意休息呀，建议您稍后开启‘疲劳状态分析’模块测一下精神度。”
                   - 例2：用户说“坐太久腰疼”，你回答：“快站起来活动一下！您可以切到‘起身行为监测’，我来指导您做康复。”
                """
            }
        ]
    return sessions[session_id]


def update_chat_history(session_id, role, content):
    history = get_chat_history(session_id)
    history.append({'role': role, 'content': content})
    # 保持最多记忆最近的 15 轮对话（一问一答算两轮），防止 token 超出
    if len(history) > 31:
        sessions[session_id] = [history[0]] + history[-30:]


# ================= 语音识别回调类 =================
class AsrCallback(RecognitionCallback):
    def __init__(self):
        super().__init__()
        self.text = ""
        self.is_done = threading.Event()

    def on_complete(self) -> None:
        self.is_done.set()

    def on_error(self, message) -> None:
        print(f"❌ 语音识别报错: {message}")
        self.is_done.set()

    def on_event(self, result: RecognitionResult) -> None:
        sentence = result.get_sentence()
        if sentence:
            if isinstance(sentence, dict) and 'text' in sentence:
                self.text = sentence['text']
            elif isinstance(sentence, list) and len(sentence) > 0:
                self.text = "".join([s.get('text', '') for s in sentence])


def speech_to_text(audio_file):
    callback = AsrCallback()
    recognition = Recognition(model='paraformer-realtime-v1', format='pcm', sample_rate=16000, callback=callback)
    recognition.start()

    with wave.open(audio_file, 'rb') as wf:
        while True:
            data = wf.readframes(3200)
            if not data:
                break
            if callback.is_done.is_set():
                break
            try:
                recognition.send_audio_frame(data)
            except Exception:
                break
            # 去掉了 time.sleep(0.01)，全速送入 API

    recognition.stop()
    callback.is_done.wait()
    return callback.text


# ================= 核心算法接口：大模型文字思考 =================
def voice_logic(user_text, session_id="default_user"):
    if not user_text or not user_text.strip():
        return "我好像没听清，请再说一次。"

    exit_keywords = ["退出", "结束", "再见", "不想继续", "停止", "清空", "重置"]
    if any(keyword in user_text for keyword in exit_keywords):
        sessions[session_id] = [get_chat_history(session_id)[0]]  # 清空记忆
        return "好的，聊天记录已清空，期待下次对话。"

    try:
        update_chat_history(session_id, 'user', user_text)
        current_history = get_chat_history(session_id)

        # 优化点：模型使用 qwen-plus，兼顾速度与指令遵循能力
        response = Generation.call(
            model='qwen-plus',
            messages=current_history,
            result_format='message'
        )

        if response.status_code == 200:
            reply_text = response.output.choices[0]['message']['content']
            update_chat_history(session_id, 'assistant', reply_text)
            return reply_text
        else:
            current_history.pop()  # 出错则撤销用户的提问
            print(f"❌ 大模型报错: {response.code} - {response.message}")
            return "我的大脑连接中断了，请稍后再试。"

    except Exception as e:
        history = get_chat_history(session_id)
        if len(history) > 1: history.pop()
        return "抱歉，我遇到了一点技术问题。"


# ================= 全链路聚合接口 =================
def process_audio_pipeline(raw_audio_path, cache_dir):
    file_id = str(uuid.uuid4())
    fixed_path = os.path.join(cache_dir, f"{file_id}.wav")
    tts_name = f"tts_{file_id}.mp3"
    tts_path = os.path.join(cache_dir, tts_name)

    # 设定固定的 Session ID
    session_id = "user_01"

    try:
        # 1. 格式转码
        audio = AudioSegment.from_file(raw_audio_path)
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        audio.export(fixed_path, format="wav")

        # 2. 语音识别 (ASR)
        user_text = speech_to_text(fixed_path)

        if not user_text:
            return {"success": False, "error": "未能从音频中识别出有效文字"}

        print(f"\n[🗣️ 用户说]: {user_text}")

        # 3. 大模型思考 (LLM) - 附带上下文
        reply_text = voice_logic(user_text, session_id)
        print(f"[🤖 AI回复]: {reply_text}\n")

        # 4. 语音合成 (TTS)
        tts_res = SpeechSynthesizer.call(
            model='sambert-zhichu-v1',
            text=reply_text,
            sample_rate=48000
        )

        if tts_res.get_audio_data():
            with open(tts_path, 'wb') as f:
                f.write(tts_res.get_audio_data())

            return {
                "success": True,
                "user_text": user_text,
                "reply": reply_text,
                "audio_filename": tts_name
            }
        else:
            return {"success": False, "error": f"TTS失败: {tts_res.message}"}

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"success": False, "error": str(e)}

    finally:
        # 5. 安全清理废弃文件
        for p in [raw_audio_path, fixed_path]:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass