// PSD2Live's command-line rig (`psd2live --input PSD --output DIR --lang en`) with rig tuning values changed,
// two keyform fixes applied to the built rig, plus the VTube Studio export of the same model.
//
// The CLI has no option for the rig tuning (the GUI's model presets, how far each part moves at the parameters'
// full values: io.github.psd2live.document.RigTuning), so this builds the same PipelineConfig the CLI builds,
// with --tune id=value applied, and runs the same pipeline: the PSD is read, the rig is built, then exported.
// Between the build and the export it can change the built rig's keyforms:
//   --neck-follow  the neck's Angle Z keyforms made again. PSD2Live's face.neck turns the neck the other way from
//                  the head (the chin goes one way, the neck under it the other), and over the whole neck layer,
//                  which here holds the shoulders and the top of the chest too. Made again, the neck behind the face
//                  turns with the face about the face's own centre of rotation, and that turn fades out down to the
//                  top of the neckwear (the choker), so the choker, the shoulders and the chest stay put.
//   --jaw-scale K  the jaw drop of the face on Mouth Open Y (PSD2Live's mouth.jaw, 15% of the mouth's opening,
//                  30% at most) times K.
// Without --tune and these the files are the CLI's.
//
// Run from a PSD2Live checkout built with `./gradlew writeRunArgs` (JDK 25), with its class path minus the
// main class (build/run/jvm.args without its last line) in an args file:
//   java @noMain.args Psd2LiveTuned.java --input X.psd --output DIR [--vts DIR] [--head-strength 1]
//        [--body-strength 1] [--tune sink=1 --tune kneesIn=0 ...] [--neck-follow] [--jaw-scale 3.3]
import io.github.psd2live.application.SourceExportKt;
import io.github.psd2live.core.BuiltRig;
import io.github.psd2live.core.ExportService;
import io.github.psd2live.core.PSD2LivePipeline;
import io.github.psd2live.core.PreviewRigSources;
import io.github.psd2live.core.RigPreviewModel;
import io.github.psd2live.document.MeshUnits;
import io.github.psd2live.document.PipelineConfig;
import io.github.psd2live.document.RigTuning;
import io.github.psd2live.document.art.SourceArt;
import io.github.psd2live.i18n.AppLanguage;
import io.github.psd2live.i18n.I18n;
import io.github.psd2live.rig.eval.CpuDeformationEvaluator;
import io.github.psd2live.rig.model.KeyformCell;
import io.github.psd2live.rig.model.KeyformGrid;
import io.github.psd2live.rig.model.MeshDeltaForm;
import io.github.psd2live.rig.model.PuppetModel;
import kotlin.jvm.JvmClassMappingKt;
import kotlin.reflect.KCallable;
import kotlin.reflect.KClass;
import kotlin.reflect.KFunction;
import kotlin.reflect.KParameter;
import kotlin.reflect.full.KClasses;

import java.lang.reflect.Method;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class Psd2LiveTuned {
	static final String FACE = "ArtMeshFace", NECK = "ArtMeshNeck", NECKWEAR = "ArtMeshNeckwear";
	static Class<?> parameterId;

	public static void main(String[] args) throws Exception {
		System.setProperty("java.awt.headless", "true");
		String input = null, output = null, vts = null;
		float head = 1f, body = 1f, jawScale = 1f;
		boolean neckFollow = false;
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
				case "--neck-follow" -> neckFollow = true;
				case "--jaw-scale" -> jawScale = Float.parseFloat(args[++i]);
				default -> throw new IllegalArgumentException("unknown argument " + args[i]);
			}
		}
		if (input == null || output == null) throw new IllegalArgumentException("--input and --output are required");
		I18n.INSTANCE.setLanguage(AppLanguage.ENGLISH, false);
		parameterId = Class.forName("io.github.psd2live.rig.model.ParameterId");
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

		// SourceExport.run: read the PSD, build the rig, export it. The build is split from the export here.
		PSD2LivePipeline pipeline = new PSD2LivePipeline();
		Method readPsd = null;   // internal, so its JVM name carries the module's suffix
		for (Method m : PSD2LivePipeline.class.getMethods()) if (m.getName().startsWith("readPsd")) readPsd = m;
		System.out.printf("%3d%%  %s%n", 4, "Reading PSD");
		SourceArt source = (SourceArt) readPsd.invoke(pipeline, Path.of(input));
		RigPreviewModel model = SourceExportKt.buildSourceExport(pipeline, source, config,
				(stage, fraction) -> System.out.printf("%3d%%  %s%n", (int) ((0.04 + fraction * 0.54) * 100), stage));
		if (neckFollow || jawScale != 1f) {
			Object puppet = model.getRig().getPuppet();
			report("built", puppet);
			if (neckFollow) puppet = neckFollow(puppet);
			if (jawScale != 1f) puppet = scaleJaw(puppet, jawScale);
			report("fixed", puppet);
			BuiltRig rig = (BuiltRig) copy(model.getRig(), Map.of("puppet", puppet));
			model = (RigPreviewModel) copy(model, Map.of("rig", rig, "sources", PreviewRigSources.Companion.of(rig, null)));
		}
		var result = pipeline.export(model, Path.of(input).getFileName().toString(), Path.of(output),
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

	// ---- the neck ---------------------------------------------------------------------------------------------

	/**
	 * The neck's Angle Z keyforms, made again. The evaluator's world is the canvas with y up (world y = -canvas y).
	 * At each Angle Z key the face turns by an angle about a centre (both read off the evaluated face); a neck
	 * vertex turns about the same centre by that angle times w, w = 1 at the top of the neck layer (behind the face)
	 * and 0 at the top of the neckwear over the neck, smoothstep between, so the neck bends into the still choker.
	 * The turn is written as a delta in the neck's parent space, which at rest maps to the world by a scale and an
	 * offset per axis (fitted; the residual is printed).
	 */
	static Object neckFollow(Object puppet) throws Exception {
		var model = (PuppetModel) puppet;
		var eval = new CpuDeformationEvaluator();
		Map<String, float[]> rest = world(eval, model, Map.of());
		float[] face = rest.get(FACE), world = rest.get(NECK);
		if (face == null || world == null) throw new IllegalStateException("no " + FACE + " or " + NECK);
		List<Object> out = new ArrayList<>();
		int changed = 0;
		for (Object d : (List<?>) prop(puppet, "drawables")) {
			@SuppressWarnings("unchecked")
			var grid = (KeyformGrid<MeshDeltaForm>) prop(d, "geometryGrid");
			int axis = !raw(prop(d, "id")).equals(NECK) || grid == null ? -1 : axisOf(grid, "ParamAngleZ");
			if (axis < 0) { out.add(d); continue; }
			float[] local = (float[]) prop(prop(d, "mesh"), "positions");
			int n = world.length / 2;
			double[] fit = new double[4];   // world = fit[0] + fit[1] * local x, fit[2] + fit[3] * local y
			double residual = 0;
			for (int ax = 0; ax < 2; ax++) {
				double sl = 0, sw = 0, sll = 0, slw = 0;
				for (int i = 0; i < n; i++) {
					double l = local[2 * i + ax], w = world[2 * i + ax];
					sl += l; sw += w; sll += l * l; slw += l * w;
				}
				fit[2 * ax + 1] = (n * slw - sl * sw) / (n * sll - sl * sl);
				fit[2 * ax] = (sw - fit[2 * ax + 1] * sl) / n;
				for (int i = 0; i < n; i++)
					residual = Math.max(residual, Math.abs(fit[2 * ax] + fit[2 * ax + 1] * local[2 * i + ax] - world[2 * i + ax]));
			}
			float top = Float.MAX_VALUE, left = Float.MAX_VALUE, right = -Float.MAX_VALUE, chin = -Float.MAX_VALUE;
			for (int i = 1; i < face.length; i += 2) chin = Math.max(chin, -face[i]);
			for (int i = 0; i < n; i++) top = Math.min(top, -world[2 * i + 1]);
			for (int i = 0; i < n; i++) if (-world[2 * i + 1] < chin - 40) {   // the neck behind the face: its width
				left = Math.min(left, world[2 * i]); right = Math.max(right, world[2 * i]);
			}
			float collar = Float.MAX_VALUE;
			for (var e : rest.entrySet()) if (e.getKey().startsWith(NECKWEAR)) {
				float[] v = e.getValue();
				for (int i = 0; i < v.length / 2; i++) if (v[2 * i] > left && v[2 * i] < right) collar = Math.min(collar, -v[2 * i + 1]);
			}
			if (!(collar > top + 32)) throw new IllegalStateException("no neckwear below the top of the neck");
			System.out.printf("neck follow: parent-space fit residual %.2f px; neck x %.0f..%.0f; full turn above y %.0f, "
					+ "none below y %.0f (the neckwear); chin y %.0f%n", residual, left, right, top, collar, chin);
			float[] keys = grid.getAxes().get(axis).getKeys();
			int zero = -1;
			for (int k = 0; k < keys.length; k++) if (keys[k] == 0f) zero = k;
			Map<Integer, double[]> turns = new HashMap<>();
			for (int k = 0; k < keys.length; k++) if (k != zero) {
				double[] t = rigid(face, world(eval, model, Map.of("ParamAngleZ", keys[k])).get(FACE));
				turns.put(k, t);
				System.out.printf("  Angle Z %+.0f: the face turns %+.2f deg about (%.0f, %.0f)%n", keys[k], Math.toDegrees(t[0]), t[1], -t[2]);
			}
			Map<String, float[]> byCoordinate = new HashMap<>();
			for (var c : grid.getCells()) byCoordinate.put(Arrays.toString(c.getCoordinate()), c.getForm().getPositionDeltas());
			List<KeyformCell<MeshDeltaForm>> cells = new ArrayList<>();
			for (var c : grid.getCells()) {
				int k = c.getCoordinate()[axis];
				if (k == zero) { cells.add(c); continue; }
				int[] atRest = c.getCoordinate().clone();
				atRest[axis] = zero;
				float[] v = byCoordinate.get(Arrays.toString(atRest)).clone();
				double[] t = turns.get(k);
				for (int i = 0; i < n; i++) {
					double w = 1 - smooth((-world[2 * i + 1] - top) / (collar - top));
					double a = t[0] * w, cos = Math.cos(a), sin = Math.sin(a);
					double dx = world[2 * i] - t[1], dy = world[2 * i + 1] - t[2];
					v[2 * i] += (float) ((t[1] + cos * dx - sin * dy - world[2 * i]) / fit[1]);
					v[2 * i + 1] += (float) ((t[2] + sin * dx + cos * dy - world[2 * i + 1]) / fit[3]);
				}
				cells.add(new KeyformCell<>(c.getCoordinate().clone(), new MeshDeltaForm(v)));
			}
			out.add(copy(d, Map.of("geometryGrid", new KeyformGrid<>(grid.getAxes(), cells))));
			changed++;
		}
		if (changed != 1) throw new IllegalStateException(NECK + " has no Angle Z keyforms");
		return copy(puppet, Map.of("drawables", out));
	}

	// ---- the jaw ----------------------------------------------------------------------------------------------

	/** Drawables keyed on Mouth Open Y alone (the face's jaw drop; the mouth's own parts have more axes): drop x k. */
	static Object scaleJaw(Object puppet, float k) {
		List<Object> out = new ArrayList<>();
		int changed = 0;
		for (Object d : (List<?>) prop(puppet, "drawables")) {
			@SuppressWarnings("unchecked")
			var grid = (KeyformGrid<MeshDeltaForm>) prop(d, "geometryGrid");
			if (grid == null || grid.getAxes().size() != 1 || axisOf(grid, "ParamMouthOpenY") != 0) { out.add(d); continue; }
			float[] keys = grid.getAxes().get(0).getKeys(), rest = null;
			for (var c : grid.getCells()) if (keys[c.getCoordinate()[0]] == 0f) rest = c.getForm().getPositionDeltas();
			List<KeyformCell<MeshDeltaForm>> cells = new ArrayList<>();
			for (var c : grid.getCells()) {
				float[] v = c.getForm().getPositionDeltas().clone();
				for (int i = 0; i < v.length; i++) v[i] = rest[i] + (v[i] - rest[i]) * k;
				cells.add(new KeyformCell<>(c.getCoordinate().clone(), new MeshDeltaForm(v)));
			}
			out.add(copy(d, Map.of("geometryGrid", new KeyformGrid<>(grid.getAxes(), cells))));
			System.out.println("jaw drop x" + k + ": " + raw(prop(d, "id")));
			changed++;
		}
		if (changed == 0) throw new IllegalStateException("no jaw drop on Mouth Open Y");
		return copy(puppet, Map.of("drawables", out));
	}

	// ---- checks -----------------------------------------------------------------------------------------------

	/**
	 * How the chin and the neck move at Angle Z +-30: the neck behind the face (above the chin) against where the
	 * face's own turn would take those points, and how far the chin drops at Mouth Open Y 1 (px).
	 */
	static void report(String label, Object puppet) throws Exception {
		var model = (PuppetModel) puppet;
		var eval = new CpuDeformationEvaluator();
		Map<String, float[]> rest = world(eval, model, Map.of());
		float[] face = rest.get(FACE), neck = rest.get(NECK);
		if (face == null || neck == null) return;
		float chin = Float.MAX_VALUE;
		for (int i = 1; i < face.length; i += 2) chin = Math.min(chin, face[i]);   // world y is up
		for (float z : new float[]{30f, -30f}) {
			Map<String, float[]> posed = world(eval, model, Map.of("ParamAngleZ", z));
			double[] t = rigid(face, posed.get(FACE));
			double chinDx = 0, neckDx = 0, faceDx = 0;
			int chins = 0, necks = 0;
			for (int i = 0; i < face.length / 2; i++) if (face[2 * i + 1] < chin + 12) { chinDx += posed.get(FACE)[2 * i] - face[2 * i]; chins++; }
			for (int i = 0; i < neck.length / 2; i++) if (neck[2 * i + 1] > chin + 40) {
				neckDx += posed.get(NECK)[2 * i] - neck[2 * i];
				faceDx += t[1] + Math.cos(t[0]) * (neck[2 * i] - t[1]) - Math.sin(t[0]) * (neck[2 * i + 1] - t[2]) - neck[2 * i];
				necks++;
			}
			System.out.printf("%s: Angle Z %+.0f  face %+.1f deg, chin dx %+.1f | neck behind the face dx %+.1f (the face's turn there %+.1f)%n",
					label, z, Math.toDegrees(t[0]), chinDx / chins, neckDx / Math.max(necks, 1), faceDx / Math.max(necks, 1));
		}
		float[] open = world(eval, model, Map.of("ParamMouthOpenY", 1f)).get(FACE);
		double drop = 0;
		for (int i = 1; i < face.length; i += 2) drop = Math.max(drop, face[i] - open[i]);
		System.out.printf("%s: Mouth Open Y 1  chin drop %.1f px%n", label, drop);
	}

	// ---- helpers ----------------------------------------------------------------------------------------------

	static Map<String, float[]> world(CpuDeformationEvaluator eval, PuppetModel model, Map<String, Float> pose) throws Exception {
		Map<Object, Float> values = new HashMap<>();
		for (var e : pose.entrySet()) values.put(parameterId.getMethod("box-impl", String.class).invoke(null, e.getKey()), e.getValue());
		@SuppressWarnings({"unchecked", "rawtypes"})
		var positions = eval.evaluate(model, (Map) values).getWorldPositions();
		Map<String, float[]> out = new HashMap<>();
		for (var e : positions.entrySet()) out.put(raw(e.getKey()), (float[]) e.getValue());
		return out;
	}

	static int axisOf(KeyformGrid<?> grid, String parameter) {
		for (int a = 0; a < grid.getAxes().size(); a++) if (raw(prop(grid.getAxes().get(a), "parameterId")).equals(parameter)) return a;
		return -1;
	}

	static float smooth(float t) {
		t = Math.max(0f, Math.min(1f, t));
		return t * t * (3f - 2f * t);
	}

	/** Least-squares rotation angle, in degrees, taking [a] to [b] (interleaved x,y). */
	static double rotation(float[] a, float[] b) {
		int n = a.length / 2;
		double ax = 0, ay = 0, bx = 0, by = 0;
		for (int i = 0; i < n; i++) { ax += a[2 * i]; ay += a[2 * i + 1]; bx += b[2 * i]; by += b[2 * i + 1]; }
		ax /= n; ay /= n; bx /= n; by /= n;
		double s = 0, c = 0;
		for (int i = 0; i < n; i++) {
			double px = a[2 * i] - ax, py = a[2 * i + 1] - ay, qx = b[2 * i] - bx, qy = b[2 * i + 1] - by;
			c += px * qx + py * qy;
			s += px * qy - py * qx;
		}
		return Math.toDegrees(Math.atan2(s, c));
	}

	/** {angle (radians), centre x, centre y} of the rotation taking [a] to [b]. */
	static double[] rigid(float[] a, float[] b) {
		double th = Math.toRadians(rotation(a, b)), c = Math.cos(th), s = Math.sin(th);
		int n = a.length / 2;
		double ax = 0, ay = 0, bx = 0, by = 0;
		for (int i = 0; i < n; i++) { ax += a[2 * i]; ay += a[2 * i + 1]; bx += b[2 * i]; by += b[2 * i + 1]; }
		ax /= n; ay /= n; bx /= n; by /= n;
		double rx = bx - (c * ax - s * ay), ry = by - (s * ax + c * ay);   // (I - R) centre = mean(b) - R mean(a)
		double det = (1 - c) * (1 - c) + s * s;
		return new double[]{th, ((1 - c) * rx - s * ry) / det, (s * rx + (1 - c) * ry) / det};
	}

	/** A Kotlin property (getters of value-class properties have mangled JVM names). */
	static Object prop(Object o, String name) {
		KClass<?> k = JvmClassMappingKt.getKotlinClass(o.getClass());
		for (KCallable<?> p : KClasses.getMemberProperties(k)) if (p.getName().equals(name)) return p.call(o);
		throw new IllegalArgumentException(o.getClass() + " has no " + name);
	}

	static String raw(Object id) { return id == null ? null : (String) prop(id, "raw"); }

	/** A data class's copy() with the named properties changed. */
	static Object copy(Object o, Map<String, Object> changes) {
		KClass<?> k = JvmClassMappingKt.getKotlinClass(o.getClass());
		for (KFunction<?> f : KClasses.getMemberFunctions(k)) {
			if (!f.getName().equals("copy")) continue;
			Map<KParameter, Object> args = new HashMap<>();
			int used = 0;
			for (KParameter p : f.getParameters()) {
				if (p.getKind() == KParameter.Kind.INSTANCE) args.put(p, o);
				else if (changes.containsKey(p.getName())) { args.put(p, changes.get(p.getName())); used++; }
			}
			if (used != changes.size()) throw new IllegalArgumentException(o.getClass() + ".copy has no " + changes.keySet());
			return f.callBy(args);
		}
		throw new IllegalArgumentException(o.getClass() + " has no copy");
	}
}
