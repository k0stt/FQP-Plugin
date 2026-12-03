// Изолированная беззвучная проверка Python RAVE -> кольцевой буфер -> гранулы -> FOA -> HRTF.
// Не заменяет интерактивный интерфейс; источники в нём остаются заранее подготовленными.
(
s = Server.local;
s.options.sampleRate = 44100;
s.options.numInputBusChannels = 0;
s.options.numOutputBusChannels = 2;
s.options.memSize = 32768;
s.options.blockSize = 64;
s.latency = 0.1;

SynthDef(\fqpBridgeGrain, { |buf=0, start=0, foaBus=16, normBus=20, markerBus=21,
    dur=0.12, az=0|
    var phase, window, signal, radians;
    phase = Line.ar(0, 1, dur, doneAction: 2);
    window = (1 - (phase * (2 * pi)).cos) * 0.5;
    signal = BufRd.ar(1, buf, start + (phase * dur * 44100), loop: 1) * window;
    radians = az * pi / 180;
    Out.ar(foaBus, [signal / sqrt(2), signal * radians.sin, 0 * signal,
        signal * radians.cos]);
    Out.ar(normBus, window);
    Out.ar(markerBus, DC.ar(1) - Delay1.ar(DC.ar(1)));
}).add;

SynthDef(\fqpBridgeSpatial, { |foaBus=16, normBus=20, foaCapture=0, binCapture=0, volume=0,
    ir0L=0, ir1L=0, ir2L=0, ir3L=0, ir4L=0, ir5L=0,
    ir0R=0, ir1R=0, ir2R=0, ir3R=0, ir4R=0, ir5R=0|
    var foa, common, speakers, leftIR, rightIR, binaural;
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
    RecordBuf.ar(foa, foaCapture);
    RecordBuf.ar(binaural, binCapture);
    Out.ar(0, Limiter.ar(binaural * Lag.kr(volume, 0.02), 0.85));
}).add;

SynthDef(\fqpBridgeMarkerCapture, { |markerBus=21, target=0|
    RecordBuf.ar(In.ar(markerBus, 1), target);
}).add;

SynthDef(\fqpBridgeReader, { |buf=0, capture=1, frames=64|
    var signal, tick, playhead;
    playhead = Phasor.ar(0, 1, 0, BufFrames.kr(buf));
    signal = BufRd.ar(1, buf, playhead, loop: 1);
    tick = Impulse.kr(44100 / 2048);
    SendReply.kr(tick, '/fqp/bridge_tick', [PulseCount.kr(tick)]);
    RecordBuf.ar(signal, capture);
    // Никогда не выдавать сигнал проверки транспорта в физический выход.
    Out.ar(0, signal * 0);
    Line.kr(0, 1, frames * 2048 / 44100, doneAction: 2);
}).add;

s.waitForBoot({
    Routine({
        var root, assetDir, port, captureLabel, volume, irArgs, raw;
        root = (PathName(thisProcess.nowExecutingPath).pathOnly
            +/+ "../../outputs/rave_streaming").standardizePath;
        assetDir = (PathName(thisProcess.nowExecutingPath).pathOnly
            +/+ "../../data/sc_prototype").standardizePath;
        File.mkdir(root);
        port = ("FQP_BRIDGE_PORT".getenv ? "57142").asInteger;
        captureLabel = ("FQP_BRIDGE_LABEL".getenv ? "cuda_silent");
        volume = ("FQP_BRIDGE_VOLUME".getenv ? "0").asFloat.clip(0, 0.1);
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
            ~bridgeClient.sendMsg('/fqp/need', tick);
        }, '/fqp/bridge_tick');
        OSCdef(\fqpBridgeStart, { |msg|
            var count;
            count = msg[1].asInteger;
            if((~bridgeStarted != true) and: { count == 64 }) {
                ~bridgeStarted = true;
                ~reader = Synth.head(s, \fqpBridgeReader, [
                    \buf, ~ring.bufnum, \capture, ~capture.bufnum, \frames, count
                ]);
                ~grainGroup = Group.after(~reader);
                ~decodeGroup = Group.after(~grainGroup);
                ~grainRoutine = Routine({
                    60.do { |i|
                        s.bind({
                            Synth.tail(~grainGroup, \fqpBridgeGrain, [
                                \buf, ~ring.bufnum, \start, ((i + 2) % 8) * 2048,
                                \foaBus, ~foaBus.index, \normBus, ~normBus.index,
                                \markerBus, ~markerBus.index, \az, (i * 30) % 360
                            ]);
                        });
                        (2048 / 44100).wait;
                    };
                }).play(TempoClock.new(1));
                Synth.head(~decodeGroup, \fqpBridgeSpatial, [
                    \foaBus, ~foaBus.index, \normBus, ~normBus.index,
                    \foaCapture, ~foaCapture.bufnum, \binCapture, ~binCapture.bufnum,
                    \volume, volume
                ] ++ irArgs);
                Synth.tail(~decodeGroup, \fqpBridgeMarkerCapture, [
                    \markerBus, ~markerBus.index, \target, ~markerCapture.bufnum
                ]);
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
        }, '/fqp/bridge_start');
        ("FQP_BRIDGE_READY " ++ ~ring.bufnum ++ " " ++ NetAddr.langPort).postln;
    }).play(AppClock);
});
)
