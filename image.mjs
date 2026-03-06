import { fal } from "@fal-ai/client";

const result = await fal.subscribe("fal-ai/sam-3/3d-body", {
  input: {
    image_url: "https://v3b.fal.media/files/b/0a8439f8/E8gEXWsl2C-Euo4dGayzi_An_zyCCnSaytVklh_99sSYt4Z4Hh5e3s7VnNlx5JfN5KuC0j_bnq1AP9JfRoAmOQz5TP0DdCYMk4796Gloe5no1vvpoqhD-p3kE.jpeg"
  },
  logs: true,
  onQueueUpdate: (update) => {
    if (update.status === "IN_PROGRESS") {
      update.logs.map((log) => log.message).forEach(console.log);
    }
  },
});
console.log(result.data);
console.log(result.requestId);
console.log("focal length");
console.log(result.data.metadata.people[0].focal_length)
console.log(result.data.metadata.people[0])