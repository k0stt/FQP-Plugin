// Отдельный потоковый C4: FQP_BRIDGE_GUI=1 включает окно, без переменной — беззвучный тест.
(
s = Server.local;
s.options.sampleRate = 44100;
s.options.numInputBusChannels = 0;
s.options.numOutputBusChannels = 2;
s.options.memSize = 32768;
s.options.blockSize = 64;
s.latency = 0.1;

SynthDef(\fqpBridgeGrain, { |buf=0, start=0, foaBus=16, normBus=20, markerBus=21,
    dur=0.12, az=0, el=0|
    var phase, window, signal, radians, elevation;
    phase = Line.ar(0, 1, dur, doneAction: 2);
    window = (1 - (phase * (2 * pi)).cos) * 0.5;
    signal = BufRd.ar(1, buf, start + (phase * dur * 44100), loop: 1) * window;
    radians = az * pi / 180;
    elevation = el * pi / 180;
    Out.ar(foaBus, [signal / sqrt(2), signal * elevation.cos * radians.sin,
        signal * elevation.sin, signal * elevation.cos * radians.cos]);
    Out.ar(normBus, window);
    Out.ar(markerBus, DC.ar(1) - Delay1.ar(DC.ar(1)));
}).add;

SynthDef(\fqpBridgeSpatial, { |foaBus=16, normBus=20, foaCapture=0, binCapture=0, volume=0,
    mode=1, record=1, meter=0,
    ir0L=0, ir1L=0, ir2L=0, ir3L=0, ir4L=0, ir5L=0,
    ir0R=0, ir1R=0, ir2R=0, ir3R=0, ir4R=0, ir5R=0|
    var foa, common, speakers, leftIR, rightIR, binaural, stereo, blend;
    foa = In.ar(foaBus, 4) / In.ar(normBus, 1).max(1);
    common = foa[0] * sqrt(2) / 6;
    speakers = [
        common + (foa[3] * 0.5), common + (foa[1] * 0.5),
        common - (foa[3] * 0.5), common - (foa[1] * 0.5),
        common + (foa[2] * 0.5), common - (foa[2] * 0.5)
    ];
    leftIR = [ir0L, ir1L, ir2L, ir3L, ir4L, ir5L];
    rightIR = [ir0R, ir1R, ir2R, ir3R, ir4R, ir5R];
    binaural = [
        Mix.fill(6, { |i| PartConv.ar(speakers[i], 512, leftIR[i]) }),
        Mix.fill(6, { |i| PartConv.ar(speakers[i], 512, rightIR[i]) })
    ];
    SendReply.kr(Impulse.kr(8) * meter, '/fqp/bridge_level',
        [Amplitude.kr(foa[0]), Amplitude.kr(binaural[0]), Amplitude.kr(binaural[1])]);
    RecordBuf.ar(foa, foaCapture, run: record);
    RecordBuf.ar(binaural, binCapture, run: record);
    stereo = [((foa[0] * sqrt(2)) + foa[1]) * 0.5,
        ((foa[0] * sqrt(2)) - foa[1]) * 0.5];
    blend = Lag.kr(mode, 0.03);
    Out.ar(0, Limiter.ar([
        (stereo[0] * (1 - blend)) + (binaural[0] * blend),
        (stereo[1] * (1 - blend)) + (binaural[1] * blend)
    ] * Lag.kr(volume, 0.02), 0.85));
}).add;

SynthDef(\fqpBridgeMarkerCapture, { |markerBus=21, target=0|
    RecordBuf.ar(In.ar(markerBus, 1), target);
}).add;

SynthDef(\fqpBridgeReader, { |buf=0, capture=1, frames=64, gui=0|
    var signal, tick, playhead;
    playhead = Phasor.ar(0, 1, 0, BufFrames.kr(buf));
    signal = BufRd.ar(1, buf, playhead, loop: 1);
    tick = Impulse.kr(44100 / 2048);
    SendReply.kr(tick, '/fqp/bridge_tick', [PulseCount.kr(tick)]);
    RecordBuf.ar(signal, capture, run: (gui < 0.5));
    // Никогда не выдавать сигнал проверки транспорта в физический выход.
    Out.ar(0, signal * 0);
    FreeSelf.kr(Done.kr(Line.kr(0, 1, frames * 2048 / 44100)) * (1 - gui));
}).add;

s.waitForBoot({
    Routine({
        var root, assetDir, port, captureLabel, volume, irArgs, raw, gui;
        root = (PathName(thisProcess.nowExecutingPath).pathOnly
            +/+ "../../outputs/rave_streaming").standardizePath;
        assetDir = (PathName(thisProcess.nowExecutingPath).pathOnly
            +/+ "../../data/sc_prototype").standardizePath;
        File.mkdir(root);
        port = ("FQP_BRIDGE_PORT".getenv ? "57142").asInteger;
        captureLabel = ("FQP_BRIDGE_LABEL".getenv ? "cuda_silent");
        volume = ("FQP_BRIDGE_VOLUME".getenv ? "0").asFloat.clip(0, 0.1);
        gui = ("FQP_BRIDGE_GUI".getenv ? "0") == "1";
        ~bridgeClient = NetAddr("127.0.0.1", port);
        ~ring = Buffer.alloc(s, 8 * 2048, 1);
        ~capture = Buffer.alloc(s, 4 * 44100, 1);
        ~foaCapture = Buffer.alloc(s, 4 * 44100, 4);
        ~binCapture = Buffer.alloc(s, 4 * 44100, 2);
        ~markerCapture = Buffer.alloc(s, 4 * 44100, 1);
        ~foaBus = Bus.audio(s, 4);
        ~normBus = Bus.audio(s, 1);
        ~markerBus = Bus.audio(s, 1);
        raw = Array.new;
        ["front", "left", "back", "right", "up", "down"].do { |direction|
            ["L", "R"].do { |ear|
                raw = raw.add(Buffer.read(s, assetDir +/+ (
                    "hrir_" ++ direction ++ "_" ++ ear ++ ".wav")));
            };
        };
        s.sync;
        ~irSpec = raw.collect { |buffer|
            var prepared;
            prepared = Buffer.alloc(s, PartConv.calcBufSize(512, buffer), 1);
            prepared.preparePartConv(buffer, 512);
            prepared
        };
        s.sync;
        raw.do(_.free);
        irArgs = Array.new;
        6.do { |i|
            irArgs = irArgs.add(("ir" ++ i ++ "L").asSymbol).add(~irSpec[i * 2].bufnum);
            irArgs = irArgs.add(("ir" ++ i ++ "R").asSymbol).add(~irSpec[i * 2 + 1].bufnum);
        };
        OSCdef(\fqpBridgeTick, { |msg|
            var tick;
            tick = msg[3].asInteger;
            ~readerTick = tick;
            ~bridgeClient.sendMsg('/fqp/need', tick);
        }, '/fqp/bridge_tick');
        OSCdef(\fqpBridgeStart, { |msg|
            var count;
            count = msg[1].asInteger;
            if((~bridgeStarted != true) and: { count == 64 }) {
                ~bridgeStarted = true;
                ~reader = Synth.head(s, \fqpBridgeReader, [
                    \buf, ~ring.bufnum, \capture, ~capture.bufnum, \frames, count,
                    \gui, gui.asInteger
                ]);
                ~grainGroup = Group.after(~reader);
                ~decodeGroup = Group.after(~grainGroup);
                ~grainMs = 120;
                ~hopMs = 2048 / 44.1;
                ~az = 0;
                ~azStep = 30;
                ~el = 0;
                ~playing = true;
                ~grainIndex = 0;
                ~master = Synth.head(~decodeGroup, \fqpBridgeSpatial, [
                    \foaBus, ~foaBus.index, \normBus, ~normBus.index,
                    \foaCapture, ~foaCapture.bufnum,
                    \binCapture, ~binCapture.bufnum, \record, gui.not.asInteger,
                    \meter, gui.asInteger,
                    \volume, volume
                ] ++ irArgs);
                if(gui) {
                    ~guiLevels = [0, 0, 0];
                    OSCdef(\fqpBridgeLevel, { |msg|
                        3.do { |i| ~guiLevels[i] = ~guiLevels[i].max(msg[i + 3]) };
                    }, '/fqp/bridge_level');
                };
                if(gui.not) {
                    Synth.tail(~decodeGroup, \fqpBridgeMarkerCapture, [
                        \markerBus, ~markerBus.index, \target, ~markerCapture.bufnum
                    ]);
                };
                ~grainRoutine = Routine({
                    var i, start;
                    while { ~bridgeStarted } {
                        if(~playing) {
                            i = ~grainIndex;
                            start = gui.if(
                                ((((~readerTick ? 0) + 2) % 8) * 2048),
                                (((i + 2) % 8) * 2048)
                            );
                            s.bind({
                                Synth.tail(~grainGroup, \fqpBridgeGrain, [
                                    \buf, ~ring.bufnum, \start, start,
                                    \dur, ~grainMs / 1000,
                                    \foaBus, ~foaBus.index, \normBus, ~normBus.index,
                                    \markerBus, ~markerBus.index,
                                    \az, (~az + (i * ~azStep)) % 360, \el, ~el
                                ]);
                            });
                            ~grainIndex = i + 1;
                            if(gui.not and: { i >= 59 }) { ~playing = false };
                        };
                        (~hopMs / 1000).wait;
                    };
                }).play(TempoClock.new(1));
                if(gui) {
                    {
                        var win, button, status, row, modeButton;
                        win = Window("Гранулярный синтез — потоковый режим", Rect(150, 120, 520, 365));
                        StaticText(win, Rect(12, 10, 490, 24)).string_(
                            "Источник: пианино C4 (Iowa). RAVE декодирует звук во время работы.");
                        button = Button(win, Rect(12, 42, 235, 30))
                            .states_([["Запуск"], ["Стоп"]])
                            .value_(1)
                            .action_({ |view|
                                ~playing = view.value == 1;
                                // Поток буферизуется и при остановленных гранулах.
                                ~master.set(\volume, ~playing.if(volume, 0));
                                status.string = ~playing.if("Гранулы звучат", "Гранулы остановлены");
                            });
                        status = StaticText(win, Rect(255, 42, 250, 30))
                            .string_("Гранулы звучат");
                        row = { |label, y, low, high, initial, setter|
                            var slider, text;
                            StaticText(win, Rect(12, y, 170, 22)).string_(label);
                            slider = Slider(win, Rect(185, y, 245, 22));
                            text = StaticText(win, Rect(438, y, 65, 22));
                            slider.value = (initial - low) / (high - low);
                            text.string = initial.round(0.1).asString;
                            slider.action = { |view|
                                var value;
                                value = (low + (view.value * (high - low))).round(0.1);
                                setter.value(value);
                                text.string = value.asString;
                            };
                            slider
                        };
                        ~guiGrain = row.value("Длина гранулы, мс", 82, 30, 250, ~grainMs,
                            { |v| ~grainMs = v });
                        ~guiHop = row.value("Шаг, мс", 114, 30, 150, ~hopMs,
                            { |v| ~hopMs = v });
                        row.value("Азимут, °", 146, 0, 359, ~az,
                            { |v| ~az = v });
                        row.value("Угол на гранулу, °", 178, -90, 90, ~azStep,
                            { |v| ~azStep = v });
                        row.value("Высота, °", 210, -60, 60, ~el,
                            { |v| ~el = v });
                        row.value("Громкость", 242, 0, 0.1, volume,
                            { |v| volume = v; ~master.set(\volume, ~playing.if(v, 0)) });
                        modeButton = Button(win, Rect(12, 278, 490, 27))
                            .states_([["Бинауральный SADIE II"], ["Стереомонитор"]])
                            .action_({ |view| ~master.set(\mode, 1 - view.value) });
                        StaticText(win, Rect(12, 312, 490, 40))
                            .string_("C4 повторяется каждые 3 с. Вход — запись, не микрофон.");
                        win.onClose = {
                            ~bridgeStarted = false;
                            ~playing = false;
                            if(~grainRoutine.notNil) { ~grainRoutine.stop };
                            ~master.set(\volume, 0);
                            ~bridgeClient.sendMsg('/fqp/quit', *~guiLevels);
                            ("FQP_BRIDGE_GUI_LEVELS " ++ ~guiLevels).postln;
                            OSCdef(\fqpBridgeLevel).free;
                        };
                        win.front;
                        if(("FQP_BRIDGE_GUI_TEST".getenv ? "0") == "1") {
                            AppClock.sched(1, {
                                button.valueAction = 0;
                                ~guiGrain.valueAction = 0.5;
                                ~guiHop.valueAction = 0.4;
                                modeButton.valueAction = 1;
                                nil
                            });
                            AppClock.sched(2, {
                                button.valueAction = 1;
                                "FQP_BRIDGE_GUI_SWITCHED".postln;
                                nil
                            });
                            AppClock.sched(4, { win.close; nil });
                        };
                    }.defer;
                };
                if(gui.not) {
                AppClock.sched((count * 2048 / 44100) + 0.3, {
                    Routine({
                        var path;
                        path = root +/+ ("bridge_" ++ captureLabel ++ "_capture.wav");
                        ~capture.write(path, "WAV", "float");
                        ~foaCapture.write(root +/+ ("bridge_" ++ captureLabel ++ "_foa.wav"), "WAV", "float");
                        ~binCapture.write(root +/+ ("bridge_" ++ captureLabel ++ "_binaural.wav"), "WAV", "float");
                        ~markerCapture.write(root +/+ ("bridge_" ++ captureLabel ++ "_markers.wav"), "WAV", "float");
                        s.sync;
                        ~bridgeClient.sendMsg('/fqp/done', count);
                        ("FQP_BRIDGE_CAPTURE " ++ path).postln;
                        OSCdef(\fqpBridgeStart).free;
                        OSCdef(\fqpBridgeTick).free;
                        if(~grainRoutine.notNil) { ~grainRoutine.stop };
                        ~ring.free;
                        ~capture.free;
                        ~foaCapture.free;
                        ~binCapture.free;
                        ~markerCapture.free;
                        ~irSpec.do(_.free);
                        s.quit;
                        0.exit;
                    }).play(AppClock);
                    nil
                });
                };
            };
        }, '/fqp/bridge_start');
        ("FQP_BRIDGE_READY " ++ ~ring.bufnum ++ " " ++ NetAddr.langPort).postln;
    }).play(AppClock);
});
)
