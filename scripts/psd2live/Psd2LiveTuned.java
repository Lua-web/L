// PSD2Live's command-line rig (`psd2live --input PSD --output DIR --lang en`) with rig tuning values changed,
// two keyform fixes applied to the built rig, plus the VTube Studio export of the same model.
//
// The CLI has no option for the rig tuning (the GUI's model presets, how far each part moves at the parameters'
// full values: io.github.psd2live.document.RigTuning), so this builds the same PipelineConfig the CLI builds,
// with --tune id=value applied, and runs the same pipeline: the PSD is read, the rig is built, then exported.
// Between the build and the export it can change the built rig's keyforms:
//   --neck-follow  coordinate the head roll, hair roots and 27 neck poses for yaw, pitch and roll.
//   --jaw-scale K  the jaw drop of the face on Mouth Open Y (PSD2Live's mouth.jaw, 15% of the mouth's opening,
//                  30% at most) times K.
// The atlas budget, mesh spacing and silhouette settings are tuned for the 4x canvas.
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
import io.github.psd2live.rig.model.KeyformAxis;
import io.github.psd2live.rig.model.RotationPivotForm;
import io.github.psd2live.rig.model.WarpLatticeForm;
import io.github.psd2live.rig.model.KeyformGrid;
import io.github.psd2live.rig.model.ChannelValue;
import io.github.psd2live.rig.model.FormChannel;
import io.github.psd2live.rig.model.ChannelGrids;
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

		// Apply the v4_4x defaults to the CLI pipeline.
		Map<String, Object> values = new HashMap<>();
		values.put("atlasSize", 4096);
		values.put("atlasBudget",new io.github.psd2live.document.AtlasBudget(4096,8,6));
		values.put("meshSpacing", 74);
		values.put("meshUnits", MeshUnits.DOCUMENT);
		values.put("meshWrap", 0f);
		values.put("headTurnStrength", head);
		values.put("bodyStrength", body);
		values.put("rigTuning", tuning);
		values.put("meshOnly", false);
		values.put("generateDeformers", true);
		values.put("seeThroughBrows", false);
		values.put("seeThroughEyes", false);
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
			if (neckFollow) puppet = neckFollow(balanceHead(puppet));
			if (jawScale != 1f) puppet = scaleJaw(puppet, jawScale);
			puppet = facialVisibility(puppet);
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

	// The original white-of-eye mask retains a narrow strip at full closure. Suppress
	// both the mask and its contents, preserving the existing expression multiplier.
	static Object facialVisibility(Object puppet) throws Exception {
		var out = new ArrayList<Object>();
		var opened = new HashMap<String, KeyformAxis>();
		for (Object d : (List<?>)prop(puppet,"drawables")) {
			String id=raw(prop(d,"id"));
			if (!id.matches("ArtMeshEyewhite[LR]")) continue;
			String side=id.substring(id.length()-1);
			var grid=(KeyformGrid<?>)prop(d,"geometryGrid");
			opened.put(side,grid.getAxes().get(axisOf(grid,"ParamEye"+side+"Open")));
		}
		int count=0;
		for (Object d : (List<?>)prop(puppet,"drawables")) {
			String id=raw(prop(d,"id"));
			if (id.matches("ArtMesh(Eyewhite[LR]|Irides[LR]2?|Eyelash[LR]3?)")) {
				String side=id.contains("L")?"L":"R";
				var axis=opened.get(side);
				var channels=new HashMap<>(((ChannelGrids)prop(d,"channelGrids")).getGridsByChannel());
				var old=channels.get(FormChannel.OPACITY);
				var axes=new ArrayList<KeyformAxis>();
				if (old!=null) axes.addAll(old.getAxes());
				axes.add(axis);
				var cells=new ArrayList<KeyformCell<ChannelValue>>();
				for (int j=0;j<axis.getKeys().length;j++) {
					float t=axis.getKeys()[j];
					float gain=id.startsWith("ArtMeshEyelash") ? smooth(t/.52f) :
							smooth((t-.1875f)/.29f);
					if (old==null) {
						cells.add(new KeyformCell<>(new int[]{j},new ChannelValue.Scalar(gain)));
					} else for (var c:old.getCells()) {
						int[] at=Arrays.copyOf(c.getCoordinate(),axes.size());
						at[axes.size()-1]=j;
						float alpha=((ChannelValue.Scalar)c.getForm()).getValue();
						cells.add(new KeyformCell<>(at,new ChannelValue.Scalar(alpha*gain)));
					}
				}
				channels.put(FormChannel.OPACITY,new KeyformGrid<>(axes,cells));
				d=copy(d,Map.of("channelGrids",new ChannelGrids(channels)));
				count++;
			}
			if (id.matches("ArtMesh(MouthClose|MouthOpen|ToothT|Tongue)")) {
				// Do not switch from the smile line to the open mouth on the
				// first small microphone movement. Blend across 12% travel.
				var channels=new HashMap<>(((ChannelGrids)prop(d,"channelGrids")).getGridsByChannel());
				var grid=channels.get(FormChannel.OPACITY);
				var axes=new ArrayList<>(grid.getAxes());
				int idx=axisOf(grid,"ParamMouthOpenY");
				var axis=axes.get(idx);
				var keys=axis.getKeys().clone();
				if(keys.length!=3 || keys[0]!=0 || keys[2]!=1)throw new IllegalStateException(id);
				keys[1]=id.startsWith("ArtMeshMouth")?.12f:.39f;
				var make=KClasses.getPrimaryConstructor(JvmClassMappingKt.getKotlinClass(KeyformAxis.class));
				axes.set(idx,make.call(prop(axis,"parameterId"),keys));
				var cells=new ArrayList<KeyformCell<ChannelValue>>();
				for (var c:grid.getCells()) {
					float value=((ChannelValue.Scalar)c.getForm()).getValue();
					float weight=id.equals("ArtMeshToothT")?.77f:1f;
					cells.add(new KeyformCell<>(c.getCoordinate().clone(),
						new ChannelValue.Scalar(Math.max(0f,Math.min(1f,value))*weight)));
				}
				channels.put(FormChannel.OPACITY,new KeyformGrid<>(axes,cells));
				d=copy(d,Map.of("channelGrids",new ChannelGrids(channels)));
			}
			out.add(d);
		}
		if (count!=10 || opened.size()!=2) throw new IllegalStateException("Check v4_4x eyelid planes");
		return copy(puppet,Map.of("drawables",out));
	}

	// ---- the neck ---------------------------------------------------------------------------------------------

	static Object balanceHead(Object puppet) {
		// Keep roll around the authored head pivot. Drive only the tilt component,
		// retaining the rest angle, body lean and proportions in every grid cell.
		List<Object> out = new ArrayList<>();
		int rotated = 0;
		for (Object d : (List<?>) prop(puppet, "deformers")) {
			String id = raw(prop(d, "id"));
			if (id.equals("DeformHeadRotation")) {
				@SuppressWarnings("unchecked")
				var grid = (KeyformGrid<RotationPivotForm>) prop(d, "geometryGrid");
				int axis = axisOf(grid, "ParamAngleZ");
				var byKey = new HashMap<String,RotationPivotForm>();
				for (var c : grid.getCells()) byKey.put(Arrays.toString(c.getCoordinate()),c.getForm());
				var cells = new ArrayList<KeyformCell<RotationPivotForm>>();
				for (var c : grid.getCells()) {
					int[] at = c.getCoordinate().clone();
					at[axis] = 1;
					var base = byKey.get(Arrays.toString(at));
					var f = c.getForm();
					float angle = base.getAngle() + .47f * (f.getAngle() - base.getAngle());
					cells.add(new KeyformCell<>(c.getCoordinate().clone(),new RotationPivotForm(
							f.getOriginX(),f.getOriginY(),angle,f.getScale())));
				}
				d = copy(d,Map.of("geometryGrid",new KeyformGrid<>(grid.getAxes(),cells)));
				rotated++;
			} else if (id.equals("DeformHairFrontFollow") || id.equals("DeformHairBackFollow")) {
				// Let the shared parent drive the crown. Taper the relative parallax
				// near the accessories. Keep the lower hair's counter-rotation.
				@SuppressWarnings("unchecked")
				var g = (KeyformGrid<WarpLatticeForm>) prop(d, "geometryGrid");
				int x = axisOf(g,"ParamAngleX"), y = axisOf(g,"ParamAngleY");
				var map = new HashMap<String,float[]>();
				for (var c : g.getCells()) map.put(Arrays.toString(c.getCoordinate()), c.getForm().getControlPoints());
				var cells = new ArrayList<KeyformCell<WarpLatticeForm>>();
				int cols = (int)prop(d,"columns") + 1, rows = (int)prop(d,"rows");
				for (var c:g.getCells()) {
					int[] at = c.getCoordinate().clone();
					at[x]=at[y]=1;
					float[] base = map.get(Arrays.toString(at)), p = c.getForm().getControlPoints().clone();
					for (int i=0; i<p.length; i++) {
						float u = (i/2/cols)/(float)rows;
						p[i] = base[i]+(p[i]-base[i])*(.16f+.43f*smooth((u-.20f)/.65f));
					}
					cells.add(new KeyformCell<>(c.getCoordinate().clone(), new WarpLatticeForm(p)));
				}
				d=copy(d,Map.of("geometryGrid",new KeyformGrid<>(g.getAxes(),cells)));
			}
			out.add(d);
		}
		if (rotated!=1) throw new IllegalStateException("Missing head rotation");
		return copy(puppet,Map.of("deformers",out));
	}

	// Evaluate the actual face at each joint pose. Use a weighted translation
	// at the mandible plus the local tilt, then taper into a fixed collar.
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
			var axes = new ArrayList<KeyformAxis>();
			for (Object deform : (List<?>)prop(puppet,"deformers")) {
				if (raw(prop(deform,"id")).equals("DeformHeadContainer")) {
					var hg = (KeyformGrid<?>)prop(deform,"geometryGrid");
					axes.add(hg.getAxes().get(axisOf(hg,"ParamAngleX")));
					axes.add(hg.getAxes().get(axisOf(hg,"ParamAngleY")));
				}
			}
			axes.add(grid.getAxes().get(axis));
			if (axes.size()!=3 || grid.getAxes().size()!=1 || residual>1) throw new IllegalStateException("Neck frame");
			float[] neutral = grid.getCells().stream().filter(c -> c.getCoordinate()[0]==1)
					.findFirst().orElseThrow().getForm().getPositionDeltas();
			List<KeyformCell<MeshDeltaForm>> cells = new ArrayList<>();
			double centerX=(left+right)*.5;
			double unit = model.getCanvasWidth()/3120.;
			for (int iz=0; iz<3; iz++) for (int iy=0; iy<3; iy++) for (int ix=0; ix<3; ix++) {
				final int[] at = {ix,iy,iz};
				var pose = new HashMap<String,Float>();
				for (int a=0; a<3; a++) pose.put(raw(prop(axes.get(a),"parameterId")),axes.get(a).getKeys()[at[a]]);
				float[] moved = world(eval,model,pose).get(FACE);
				double th = Math.toRadians(rotation(face,moved));
				double tx=0,ty=0,total=0;
				for (int i=0;i<face.length;i+=2) {
					double w = Math.exp(-Math.pow((face[i]-centerX)/(122*unit),2)-Math.pow((face[i+1]+chin)/(85*unit),2));
					total+=w; tx+=w*(moved[i]-face[i]); ty+=w*(moved[i+1]-face[i+1]);
				}
				tx/=total; ty/=total;
				float[] v=neutral.clone();
				for (int i=0;i<n;i++) {
					double x=world[2*i]-centerX, y=world[2*i+1]+chin;
					double w=1-smooth((float)((-world[2*i+1] - top) / (collar-top)));
					// Vertical change is bounded so that adjacent rows cannot cross at a nod.
					double a=th*.26*w;
					double dx = 66*unit*Math.tanh(tx/(84*unit))*w + (Math.cos(a)-1)*x-Math.sin(a)*y;
					double dy = 19*unit*Math.tanh(ty/(38*unit))*w + Math.sin(a)*x+(Math.cos(a)-1)*y;
					v[2*i]+=(float)(dx/fit[1]);
					v[2*i+1]+=(float)(dy/fit[3]);
				}
				cells.add(new KeyformCell<>(at,new MeshDeltaForm(v)));
			}
			out.add(copy(d,Map.of("geometryGrid",new KeyformGrid<>(axes,cells))));
			System.out.println("Neck XYZ forms: "+cells.size());
			changed++;
		}
		if (changed != 1) throw new IllegalStateException(NECK + " has no Angle Z keyforms");
		return copy(puppet, Map.of("drawables", out));
	}

	// ---- the jaw ----------------------------------------------------------------------------------------------

	/** Drawables keyed on Mouth Open Y alone (the face's jaw drop; the mouth's own parts have more axes): drop x k. */
	static Object scaleJaw(Object puppet, float k) throws Exception {
		PuppetModel model = (PuppetModel)puppet;
		float[] face = world(new CpuDeformationEvaluator(),model,Map.of()).get(FACE);
		float chin=Float.POSITIVE_INFINITY, mid=0;
		for(int i=1;i<face.length;i+=2) if(face[i]<chin) {chin=face[i];mid=face[i-1];}
		float unit=model.getCanvasWidth()/3120f;
		List<Object> out = new ArrayList<>();
		int changed = 0;
		for (Object d : (List<?>) prop(puppet, "drawables")) {
			@SuppressWarnings("unchecked")
			var grid = (KeyformGrid<MeshDeltaForm>) prop(d, "geometryGrid");
			if (!FACE.equals(raw(prop(d,"id"))) || grid == null || grid.getAxes().size() != 1 || axisOf(grid, "ParamMouthOpenY") != 0) { out.add(d); continue; }
			float[] keys = grid.getAxes().get(0).getKeys(), rest = null;
			for (var c : grid.getCells()) if (keys[c.getCoordinate()[0]] == 0f) rest = c.getForm().getPositionDeltas();
			List<KeyformCell<MeshDeltaForm>> cells = new ArrayList<>();
			for (var c : grid.getCells()) {
				float[] v = c.getForm().getPositionDeltas().clone();
				for (int i=0;i<v.length;i+=2) {
					// Preserve the cheek line and ears. Only the lower mandible
					// takes the full opening, blending towards the hinge.
					float jaw=smooth(1f - (face[i+1]-chin)/(185*unit));
					float side=smooth(1f - Math.abs(face[i]-mid)/(290*unit));
					float gain=1+(k-1)*jaw*(.66f+.34f*side);
					v[i]=rest[i]+(v[i]-rest[i])*gain;
					v[i+1]=rest[i+1]+(v[i+1]-rest[i+1])*gain;
				}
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
