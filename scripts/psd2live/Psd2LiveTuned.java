// PSD2Live's command-line rig (`psd2live --input PSD --output DIR --lang en`) with rig tuning values changed,
// plus the VTube Studio export of the same model.
//
// The CLI has no option for the rig tuning (the GUI's model presets, how far each part moves at the parameters'
// full values: io.github.psd2live.document.RigTuning), so this builds the same PipelineConfig the CLI builds,
// with --tune id=value applied, and runs the same pipeline. Without --tune the files are the CLI's.
//
// Run from a PSD2Live checkout built with `./gradlew writeRunArgs` (JDK 25), with its class path minus the
// main class (build/run/jvm.args without its last line) in an args file:
//   java @noMain.args Psd2LiveTuned.java --input X.psd --output DIR [--vts DIR] [--head-strength 1]
//        [--body-strength 1] [--tune sink=1 --tune kneesIn=0 ...]
import io.github.psd2live.application.SourceExportKt;
import io.github.psd2live.core.ExportService;
import io.github.psd2live.core.PSD2LivePipeline;
import io.github.psd2live.document.MeshUnits;
import io.github.psd2live.document.PipelineConfig;
import io.github.psd2live.document.RigTuning;
import io.github.psd2live.i18n.AppLanguage;
import io.github.psd2live.i18n.I18n;
import kotlin.jvm.JvmClassMappingKt;
import kotlin.reflect.KClass;
import kotlin.reflect.KFunction;
import kotlin.reflect.KParameter;
import kotlin.reflect.full.KClasses;

import java.nio.file.Path;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

public class Psd2LiveTuned {
	public static void main(String[] args) throws Exception {
		System.setProperty("java.awt.headless", "true");
		String input = null, output = null, vts = null;
		float head = 1f, body = 1f;
		Map<String, Float> tune = new LinkedHashMap<>();
		for (int i = 0; i < args.length; i++) {
			switch (args[i]) {
				case "--input" -> input = args[++i];
				case "--output" -> output = args[++i];
				case "--vts" -> vts = args[++i];
				case "--head-strength" -> head = Float.parseFloat(args[++i]);
				case "--body-strength" -> body = Float.parseFloat(args[++i]);
				case "--tune" -> {
					String[] kv = args[++i].split("=", 2);
					tune.put(kv[0], Float.parseFloat(kv[1]));
				}
				default -> throw new IllegalArgumentException("unknown argument " + args[i]);
			}
		}
		if (input == null || output == null) throw new IllegalArgumentException("--input and --output are required");
		I18n.INSTANCE.setLanguage(AppLanguage.ENGLISH, false);
		RigTuning tuning = new RigTuning();
		for (var e : tune.entrySet()) tuning = tuning.with(e.getKey(), e.getValue());

		// The CLI's PipelineConfig (HeadlessMain), every other field at its default.
		Map<String, Object> values = new HashMap<>();
		values.put("atlasSize", 4096);
		values.put("meshSpacing", 64);
		values.put("meshUnits", MeshUnits.DOCUMENT);
		values.put("meshWrap", 0f);
		values.put("headTurnStrength", head);
		values.put("bodyStrength", body);
		values.put("rigTuning", tuning);
		values.put("meshOnly", false);
		values.put("generateDeformers", true);
		values.put("seeThroughBrows", true);
		values.put("seeThroughEyes", true);
		values.put("seeThroughOpacity", 0.5f);
		values.put("exportMotions", true);
		values.put("generatePhysics", true);
		values.put("exportCmo3", true);
		values.put("exportMoc3", true);
		values.put("exportJson", true);
		KClass<PipelineConfig> kind = JvmClassMappingKt.getKotlinClass(PipelineConfig.class);
		KFunction<PipelineConfig> constructor = KClasses.getPrimaryConstructor(kind);
		Map<KParameter, Object> arguments = new HashMap<>();
		for (KParameter p : constructor.getParameters()) {
			if (values.containsKey(p.getName())) arguments.put(p, values.remove(p.getName()));
		}
		if (!values.isEmpty()) throw new IllegalStateException("PipelineConfig has no " + values.keySet());
		PipelineConfig config = constructor.callBy(arguments);
		System.out.println("rig tuning changes: " + tune);

		var result = SourceExportKt.run(new PSD2LivePipeline(), Path.of(input), Path.of(output), config,
				(stage, fraction) -> System.out.printf("%3d%%  %s%n", (int) (fraction * 100), stage));
		System.out.println("exported " + result.getExportedFiles().size() + " files");
		result.getExportedFiles().forEach(f -> System.out.println("  " + f.getPath() + " (" + f.getBytes() + " bytes)"));
		result.getWarnings().forEach(w -> System.err.println("warning: " + w));

		if (vts != null) {
			var preview = result.getPreviewModel();
			var target = ExportService.INSTANCE.registry(preview.getConfig()).get("vtube-studio");
			String base = Path.of(input).getFileName().toString().replaceFirst("\\.[^.]*$", "");
			var report = ExportService.INSTANCE.export(preview, target,
					ExportService.INSTANCE.options(target, base, preview.getConfig(), Map.of()), Path.of(vts));
			System.out.println("vtube-studio: " + report.getFiles().size() + " files, " + report.getLosses().size() + " losses");
		}
		System.exit(0);
	}
}
