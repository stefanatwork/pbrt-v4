// pbrt is Copyright(c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys.
// The pbrt source code is licensed under the Apache License, Version 2.0.
// SPDX: Apache-2.0

#include <gtest/gtest.h>

#include <pbrt/cameras.h>
#include <pbrt/cpu/aggregates.h>
#include <pbrt/cpu/embree.h>
#include <pbrt/cpu/integrators.h>
#include <pbrt/filters.h>
#include <pbrt/lights.h>
#include <pbrt/materials.h>
#include <pbrt/options.h>
#include <pbrt/pbrt.h>
#include <pbrt/samplers.h>
#include <pbrt/shapes.h>
#include <pbrt/textures.h>
#include <pbrt/util/color.h>
#include <pbrt/util/colorspace.h>
#include <pbrt/util/image.h>
#include <pbrt/util/mesh.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/vecmath.h>

#include <memory>

using namespace pbrt;

TEST(EmbreeMotion, AnimatedInstances) {
    Transform identity;
    TriangleMesh mesh(
        identity, false, {0, 1, 2, 3, 4, 5},
        {{-2, -2, 0}, {2, -2, 0}, {0, 2, 0}, {-2, -2, 1}, {2, -2, 1}, {0, 2, 1}}, {}, {},
        {}, {}, Allocator());
    auto triangles = Triangle::CreateTriangles(&mesh, Allocator());
    DiffuseMaterial frontMaterial(nullptr, nullptr, nullptr);
    DiffuseMaterial backMaterial(nullptr, nullptr, nullptr);
    MediumInterface medium;
    FloatConstantTexture transparent(0);
    GeometricPrimitive front(triangles[0], &frontMaterial, nullptr, medium, &transparent);
    SimplePrimitive back(triangles[1], &backMaterial);
    BVHAggregate child({Primitive(&front), Primitive(&back)});

    Transform start = Translate(Vector3f(-2, 0, 3)) * RotateZ(-35) * Scale(1, 2, 1);
    Transform end = Translate(Vector3f(2, 1, 4)) * RotateZ(45) * Scale(2, 1, 1);
    AnimatedTransform motion(start, 0, end, 1);
    AnimatedPrimitive moving(&child, motion);
    SimplePrimitive other(triangles[1], &frontMaterial);
    Transform offset = Translate(Vector3f(12, 0, 0));
    AnimatedTransform otherMotion(offset * start, 0, offset * end, 1);
    AnimatedPrimitive otherMoving(&other, otherMotion);
    std::vector<Primitive> prims = {Primitive(&moving), Primitive(&otherMoving)};
    BVHAggregate bvh(prims);
    EmbreeAggregate embree(prims);

    for (Float time : {-1.f, 0.f, .2f, .5f, .8f, 1.f, 2.f}) {
        Point3f center = motion.Interpolate(time)(Point3f(0, 0, 0));
        Ray ray(Point3f(center.x, center.y, 0), Vector3f(0, 0, 1), time);
        auto expected = bvh.Intersect(ray, 10);
        auto actual = embree.Intersect(ray, 10);
        ASSERT_TRUE(expected.has_value());
        ASSERT_TRUE(actual.has_value());
        EXPECT_NEAR(actual->tHit, expected->tHit, 1e-4f);
        EXPECT_EQ(actual->intr.material, Material(&backMaterial));
        EXPECT_EQ(embree.IntersectP(ray, expected->tHit - .1f),
                  bvh.IntersectP(ray, expected->tHit - .1f));
        EXPECT_TRUE(embree.IntersectP(ray, 10));
        EXPECT_FALSE(embree.IntersectP(
            Ray(Point3f(center.x + 30, center.y, 0), Vector3f(0, 0, 1), time), 10));

        Point3f otherCenter = otherMotion.Interpolate(time)(Point3f(0, 0, 0));
        Ray otherRay(Point3f(otherCenter.x, otherCenter.y, 0), Vector3f(0, 0, 1), time);
        auto otherHit = embree.Intersect(otherRay, 10);
        ASSERT_TRUE(otherHit.has_value());
        EXPECT_EQ(otherHit->intr.material, Material(&frontMaterial));
        EXPECT_TRUE(embree.IntersectP(otherRay, 10));
    }

    // pbrt clamps animation outside its range; Embree's time ranges can hide it.
    AnimatedTransform partial(start, .25f, end, .75f);
    AnimatedPrimitive partialMoving(&child, partial);
    EmbreeAggregate partialEmbree({Primitive(&partialMoving)});
    for (Float time : {0.f, .5f, 1.f}) {
        Point3f center = partial.Interpolate(time)(Point3f(0, 0, 0));
        Ray ray(Point3f(center.x, center.y, 0), Vector3f(0, 0, 1), time);
        auto expected = partialMoving.Intersect(ray, 10);
        auto actual = partialEmbree.Intersect(ray, 10);
        ASSERT_TRUE(expected.has_value());
        ASSERT_TRUE(actual.has_value());
        EXPECT_NEAR(actual->tHit, expected->tHit, 1e-4f);
        EXPECT_EQ(partialEmbree.IntersectP(ray, 10), partialMoving.IntersectP(ray, 10));
    }
}

TEST(EmbreeMotion, NestedAndShearedAnimations) {
    Transform identity;
    Sphere sphere(&identity, &identity, false, 1, -1, 1, 360);
    SimplePrimitive base(&sphere, nullptr);
    AnimatedTransform innerMotion(Translate(Vector3f(-1, 0, 0)), 0,
                                  Translate(Vector3f(1, 0, 0)), 1);
    AnimatedPrimitive inner(&base, innerMotion);
    AnimatedTransform outerMotion(Translate(Vector3f(0, 0, 4)), 0,
                                  Translate(Vector3f(0, 1, 5)), 1);
    AnimatedPrimitive outer(&inner, outerMotion);
    EmbreeAggregate embree({Primitive(&outer)});
    for (Float time : {0.f, .5f, 1.f}) {
        Point3f center = outerMotion.Interpolate(time)(
            innerMotion.Interpolate(time)(Point3f(0, 0, 0)));
        Ray ray(Point3f(center.x, center.y, 0), Vector3f(0, 0, 1), time);
        auto expected = outer.Intersect(ray, 10);
        auto actual = embree.Intersect(ray, 10);
        ASSERT_TRUE(expected.has_value());
        ASSERT_TRUE(actual.has_value());
        EXPECT_NEAR(actual->tHit, expected->tHit, 1e-4f);
        EXPECT_EQ(embree.IntersectP(ray, 10), outer.IntersectP(ray, 10));
    }

    SquareMatrix<4> shear;
    shear[1][0] = .4f;
    AnimatedTransform sheared(Translate(Vector3f(-1, 0, 4)) * Transform(shear), 0,
                              Translate(Vector3f(1, 0, 4)) * Transform(shear), 1);
    AnimatedPrimitive movingShear(&base, sheared);
    EmbreeAggregate shearedEmbree({Primitive(&movingShear)});
    for (Float time : {0.f, .5f, 1.f}) {
        Point3f center = sheared.Interpolate(time)(Point3f(0, 0, 0));
        Ray ray(Point3f(center.x, center.y, 0), Vector3f(0, 0, 1), time);
        auto expected = movingShear.Intersect(ray, 10);
        auto actual = shearedEmbree.Intersect(ray, 10);
        ASSERT_TRUE(expected.has_value());
        ASSERT_TRUE(actual.has_value());
        EXPECT_NEAR(actual->tHit, expected->tHit, 1e-4f);
        EXPECT_EQ(shearedEmbree.IntersectP(ray, 10), movingShear.IntersectP(ray, 10));
    }
}

TEST(EmbreeCurves, GroupedHitsAndAlpha) {
    Transform identity;
    Normal3f normals[] = {{0, 0, 1}, {0, 0, 1}};
    DiffuseMaterial materialA(nullptr, nullptr, nullptr);
    DiffuseMaterial materialB(nullptr, nullptr, nullptr);
    CurveType types[] = {CurveType::Flat, CurveType::Flat, CurveType::Cylinder,
                         CurveType::Ribbon};
    std::vector<std::unique_ptr<CurveCommon>> commons;
    std::vector<std::unique_ptr<Curve>> curves;
    std::vector<std::unique_ptr<SimplePrimitive>> simplePrims;
    std::vector<Primitive> prims;
    for (int i = 0; i < 4; ++i) {
        Float x = i - 2;
        Point3f cp[] = {{x, -1, 3}, {x, -1.f / 3, 3},
                        {x, 1.f / 3, 3}, {x, 1, 3}};
        commons.push_back(std::make_unique<CurveCommon>(
            pstd::MakeConstSpan(cp), .4f, .4f, types[i], pstd::MakeConstSpan(normals),
            &identity, &identity, false));
        curves.push_back(std::make_unique<Curve>(commons.back().get(), 0, 1));
        simplePrims.push_back(std::make_unique<SimplePrimitive>(
            curves.back().get(), i % 2 ? Material(&materialB) : Material(&materialA)));
        prims.emplace_back(simplePrims.back().get());
    }

    // A masked curve in front of one grouped curve must not hide it.
    Point3f cp[] = {{-1, -1, 2}, {-1, -1.f / 3, 2},
                    {-1, 1.f / 3, 2}, {-1, 1, 2}};
    CurveCommon maskedCommon(pstd::MakeConstSpan(cp), .4f, .4f, CurveType::Flat,
                             pstd::MakeConstSpan(normals), &identity, &identity, false);
    Curve maskedCurve(&maskedCommon, 0, 1);
    MediumInterface medium;
    FloatConstantTexture transparent(0);
    GeometricPrimitive masked(&maskedCurve, &materialA, nullptr, medium, &transparent);
    prims.emplace_back(&masked);

    TriangleMesh mesh(identity, false, {0, 1, 2},
                      {{2, -1, 3}, {4, -1, 3}, {3, 1, 3}},
                      {}, {}, {}, {}, Allocator());
    auto triangles = Triangle::CreateTriangles(&mesh, Allocator());
    SimplePrimitive triangle(triangles[0], &materialB);
    prims.emplace_back(&triangle);

    EmbreeAggregate embree(prims);
    for (int i = 0; i < 4; ++i) {
        Ray ray(Point3f(i - 2, 0, 0), Vector3f(0, 0, 1));
        auto expected = simplePrims[i]->Intersect(ray, 5);
        auto actual = embree.Intersect(ray, 5);
        ASSERT_TRUE(expected.has_value());
        ASSERT_TRUE(actual.has_value());
        EXPECT_NEAR(actual->tHit, expected->tHit, 1e-5f);
        EXPECT_EQ(actual->intr.material, expected->intr.material);
        EXPECT_FALSE(embree.IntersectP(ray, 2.5f));
        EXPECT_TRUE(embree.IntersectP(ray, 5));
    }

    // Also cover a scene containing only grouped curves.
    EmbreeAggregate onlyCurves({prims[0], prims[1]});
    Ray ray(Point3f(-1, 0, 0), Vector3f(0, 0, 1));
    auto hit = onlyCurves.Intersect(ray, 5);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->intr.material, Material(&materialB));
    EXPECT_TRUE(onlyCurves.IntersectP(ray, 5));

    Ray triangleRay(Point3f(3, 0, 0), Vector3f(0, 0, 1));
    auto triangleHit = embree.Intersect(triangleRay, 5);
    ASSERT_TRUE(triangleHit.has_value());
    EXPECT_EQ(triangleHit->intr.material, Material(&materialB));
    EXPECT_TRUE(embree.IntersectP(triangleRay, 5));

    FloatConstantTexture fractional(.5f);
    GeometricPrimitive fractionalCurve(&maskedCurve, &materialA, nullptr, medium,
                                       &fractional);
    std::vector<Primitive> alphaPrims = {Primitive(&fractionalCurve), prims[1]};
    BVHAggregate bvh(alphaPrims);
    EmbreeAggregate alphaEmbree(alphaPrims);
    int frontHits = 0, rearHits = 0;
    for (int i = 0; i < 100; ++i) {
        Ray alphaRay(Point3f(-1.15f + .003f * i, 0, 0), Vector3f(0, 0, 1));
        auto expected = bvh.Intersect(alphaRay, 5);
        auto actual = alphaEmbree.Intersect(alphaRay, 5);
        ASSERT_TRUE(expected.has_value());
        ASSERT_TRUE(actual.has_value());
        EXPECT_NEAR(actual->tHit, expected->tHit, 1e-5f);
        EXPECT_EQ(alphaEmbree.IntersectP(alphaRay, 2.5f),
                  bvh.IntersectP(alphaRay, 2.5f));
        actual->tHit < 2.5f ? ++frontHits : ++rearHits;
    }
    EXPECT_GT(frontHits, 0);
    EXPECT_GT(rearHits, 0);
}

TEST(EmbreeCurves, ReconstructInteraction) {
    Transform identity;
    Normal3f normals[] = {{0, 0, 1}, {0, 0, 1}};
    Point3f cp[] = {{0, -1, 3}, {0, -1.f / 3, 3}, {0, 1.f / 3, 3}, {0, 1, 3}};
    for (Transform renderFromObject :
         {identity, Translate(Vector3f(1, -2, .5f)) * Scale(1.3f, .7f, 1.1f),
          Translate(Vector3f(1, -2, .5f)) * Scale(-1.3f, .7f, 1.1f)}) {
        Transform objectFromRender = Inverse(renderFromObject);
        for (CurveType type : {CurveType::Flat, CurveType::Cylinder, CurveType::Ribbon}) {
            CurveCommon common(pstd::MakeConstSpan(cp), .4f, .4f, type,
                               pstd::MakeConstSpan(normals), &renderFromObject,
                               &objectFromRender, false);
            Curve curve(&common, .25f, .75f);
            for (Vector3f d :
                 {Vector3f(0, 0, 1), Vector3f(.2f, .3f, 1), Vector3f(-.2f, .3f, -1)})
                for (Float x : {-.1f, 0.f, .1f}) {
                    Ray ray(renderFromObject(Point3f(x, .25f, 3) - 3 * d),
                            renderFromObject(d));
                    auto expected = curve.Intersect(ray, 5);
                    ASSERT_TRUE(expected.has_value());
                    Float segmentU = (expected->intr.uv.x - .25f) / .5f;
                    SurfaceInteraction actual =
                        curve.InteractionFromEmbree(ray, expected->tHit, segmentU);
                    EXPECT_NEAR(actual.uv.x, expected->intr.uv.x, 1e-4f);
                    EXPECT_NEAR(actual.uv.y, expected->intr.uv.y, 1e-4f);
                    EXPECT_NEAR(Dot(actual.n, expected->intr.n), 1, 1e-4f);

                    Point3f p;
                    Normal3f n;
                    Point2f uv;
                    curve.AlphaGeometryFromEmbree(ray, expected->tHit, segmentU, &p, &n,
                                                  &uv);
                    EXPECT_LT(Distance(p, actual.p()), 1e-5f);
                    EXPECT_NEAR(Dot(n, actual.n), 1, 1e-5f);
                    EXPECT_EQ(uv, actual.uv);
                }
        }
    }
}

TEST(EmbreeCurves, UniformlyScaledWidths) {
    Point3f cp[] = {{0, -1, 3}, {0, -1.f / 3, 3}, {0, 1.f / 3, 3}, {0, 1, 3}};
    Normal3f normals[] = {{0, 0, 1}, {0, 0, 1}};
    for (Float scale : {.25f, 7.f, -7.f}) {
        Transform renderFromObject = Translate(Vector3f(1, -2, .5f)) *
                                     Rotate(23, Vector3f(0, 1, 0)) *
                                     Scale(scale, scale, scale);
        Transform objectFromRender = Inverse(renderFromObject);
        CurveCommon common(pstd::MakeConstSpan(cp), .4f, .4f, CurveType::Flat,
                           pstd::MakeConstSpan(normals), &renderFromObject,
                           &objectFromRender, false);
        Curve curve(&common, 0, 1);
        SimplePrimitive primitive(&curve, nullptr);
        BVHAggregate bvh({Primitive(&primitive)});
        EmbreeAggregate embree({Primitive(&primitive)});
        for (Float x : {.15f, .3f}) {
            Ray ray(renderFromObject(Point3f(x, 0, 0)),
                    renderFromObject(Vector3f(0, 0, 1)));
            EXPECT_EQ(embree.Intersect(ray, 5).has_value(),
                      bvh.Intersect(ray, 5).has_value());
            EXPECT_EQ(embree.IntersectP(ray, 5), bvh.IntersectP(ray, 5));
        }
    }
}

TEST(EmbreeAlpha, GroupedTriangles) {
    Transform identity;
    TriangleMesh mesh(identity, false, {0, 1, 2, 3, 4, 5},
                      {{-2, -2, 1}, {2, -2, 1}, {0, 2, 1},
                       {-2, -2, 2}, {2, -2, 2}, {0, 2, 2}},
                      {}, {}, {}, {}, Allocator());
    auto triangles = Triangle::CreateTriangles(&mesh, Allocator());
    ASSERT_EQ(triangles.size(), 2);
    MediumInterface medium;
    FloatConstantTexture transparent(0), fractional(.5f);
    SimplePrimitive rear(triangles[1], nullptr);

    EmbreeAggregate partialMesh({Primitive(&rear)});
    Ray center(Point3f(0, 0, 0), Vector3f(0, 0, 1));
    EXPECT_FALSE(partialMesh.Intersect(center, 1.5f).has_value());
    EXPECT_FALSE(partialMesh.IntersectP(center, 1.5f));
    EXPECT_TRUE(partialMesh.IntersectP(center, 3));

    for (FloatTexture alpha : {FloatTexture(&transparent), FloatTexture(&fractional)}) {
        GeometricPrimitive front(triangles[0], nullptr, nullptr, medium, alpha);
        std::vector<Primitive> prims = {Primitive(&front), Primitive(&rear)};
        BVHAggregate bvh(prims);
        EmbreeAggregate embree(prims);
        int frontHits = 0, rearHits = 0;
        for (int i = 0; i < 100; ++i) {
            Ray ray(Point3f(-.5f + .01f * i, 0, 0), Vector3f(0, 0, 1));
            auto expected = bvh.Intersect(ray, 3);
            auto actual = embree.Intersect(ray, 3);
            ASSERT_TRUE(expected.has_value());
            ASSERT_TRUE(actual.has_value());
            EXPECT_NEAR(actual->tHit, expected->tHit, 1e-5f);
            EXPECT_EQ(embree.IntersectP(ray, 1.5f), bvh.IntersectP(ray, 1.5f));
            EXPECT_TRUE(embree.IntersectP(ray, 3));
            if (actual->tHit < 1.5f)
                ++frontHits;
            else
                ++rearHits;
        }
        EXPECT_GT(rearHits, 0);
        if (alpha == FloatTexture(&fractional))
            EXPECT_GT(frontHits, 0);
        else
            EXPECT_EQ(frontHits, 0);
    }
}

TEST(EmbreeAlpha, FractionalLayersUseDifferentSamples) {
    Transform identity;
    TriangleMesh mesh(identity, false, {0, 1, 2, 3, 4, 5},
                      {{-2, -2, 1}, {2, -2, 1}, {0, 2, 1},
                       {-2, -2, 2}, {2, -2, 2}, {0, 2, 2}},
                      {}, {}, {}, {}, Allocator());
    auto triangles = Triangle::CreateTriangles(&mesh, Allocator());
    MediumInterface medium;
    FloatConstantTexture fractional(.5f);
    GeometricPrimitive front(triangles[0], nullptr, nullptr, medium, &fractional);
    GeometricPrimitive back(triangles[1], nullptr, nullptr, medium, &fractional);
    std::vector<Primitive> prims = {Primitive(&front), Primitive(&back)};
    BVHAggregate bvh(prims);
    EmbreeAggregate embree(prims);
    int rearHits = 0;
    for (int i = 0; i < 100; ++i) {
        Ray ray(Point3f(-.5f + .01f * i, 0, 0), Vector3f(0, 0, 1));
        auto expected = bvh.Intersect(ray, 3);
        auto actual = embree.Intersect(ray, 3);
        ASSERT_EQ(actual.has_value(), expected.has_value());
        if (expected) {
            EXPECT_NEAR(actual->tHit, expected->tHit, 1e-5f);
            rearHits += expected->tHit > 1.5f;
        }
    }
    EXPECT_GT(rearHits, 0);
}

TEST(EmbreeAlpha, CoincidentAndInstancedTriangles) {
    Transform identity;
    TriangleMesh mesh(identity, false, {0, 1, 2},
                      {{-2, -2, 1}, {2, -2, 1}, {0, 2, 1}},
                      {}, {}, {}, {}, Allocator());
    TriangleMesh opaqueMesh(identity, false, {0, 1, 2},
                            {{-2, -2, 1}, {2, -2, 1}, {0, 2, 1}},
                            {}, {}, {}, {}, Allocator());
    auto triangles = Triangle::CreateTriangles(&mesh, Allocator());
    auto opaqueTriangles = Triangle::CreateTriangles(&opaqueMesh, Allocator());
    MediumInterface medium;
    FloatConstantTexture transparent(0);
    GeometricPrimitive masked(triangles[0], nullptr, nullptr, medium, &transparent);
    SimplePrimitive opaque(opaqueTriangles[0], nullptr);
    Transform translate = Translate(Vector3f(0, 0, 1));
    TransformedPrimitive instance(Primitive(&masked), &translate);
    Ray ray(Point3f(0, 0, 0), Vector3f(0, 0, 1));

    EmbreeAggregate coincident({Primitive(&masked), Primitive(&opaque)});
    EXPECT_TRUE(coincident.Intersect(ray, 3).has_value());
    EXPECT_TRUE(coincident.IntersectP(ray, 3));

    EmbreeAggregate instanced({Primitive(&instance), Primitive(&opaque)});
    auto hit = instanced.Intersect(ray, 3);
    ASSERT_TRUE(hit.has_value());
    EXPECT_NEAR(hit->tHit, 1, 1e-5f);
    EmbreeAggregate maskedInstance({Primitive(&instance)});
    EXPECT_FALSE(maskedInstance.Intersect(ray, 3).has_value());
    EXPECT_FALSE(maskedInstance.IntersectP(ray, 3));
    EXPECT_FALSE(instanced.IntersectP(
        Ray(Point3f(0, 0, 1.5f), Vector3f(0, 0, 1)), 1));
}

TEST(EmbreeAlpha, UserPrimitiveAndFractionalInstance) {
    Transform identity, translate = Translate(Vector3f(0, 0, 3));
    Sphere sphere(&identity, &identity, false, 1, -1, 1, 360);
    MediumInterface medium;
    FloatConstantTexture transparent(0), fractional(.5f);
    GeometricPrimitive maskedSphere(&sphere, nullptr, nullptr, medium, &transparent);
    EmbreeAggregate embreeSphere({Primitive(&maskedSphere)});
    Ray sphereRay(Point3f(0, 0, -3), Vector3f(0, 0, 1));
    EXPECT_FALSE(embreeSphere.Intersect(sphereRay, 10).has_value());
    EXPECT_FALSE(embreeSphere.IntersectP(sphereRay, 10));

    TriangleMesh mesh(identity, false, {0, 1, 2},
                      {{-2, -2, 0}, {2, -2, 0}, {0, 2, 0}},
                      {}, {}, {}, {}, Allocator());
    auto triangles = Triangle::CreateTriangles(&mesh, Allocator());
    GeometricPrimitive maskedTriangle(triangles[0], nullptr, nullptr, medium, &fractional);
    TransformedPrimitive instance(Primitive(&maskedTriangle), &translate);
    std::vector<Primitive> prims = {Primitive(&instance)};
    BVHAggregate bvh(prims);
    EmbreeAggregate embree(prims);
    int hits = 0, misses = 0;
    for (int i = 0; i < 100; ++i) {
        Ray ray(Point3f(-.5f + .01f * i, 0, 0), Vector3f(0, 0, 1));
        bool expected = bvh.Intersect(ray, 5).has_value();
        EXPECT_EQ(embree.Intersect(ray, 5).has_value(), expected);
        EXPECT_EQ(embree.IntersectP(ray, 5), bvh.IntersectP(ray, 5));
        expected ? ++hits : ++misses;
    }
    EXPECT_GT(hits, 0);
    EXPECT_GT(misses, 0);
}

static std::string inTestDir(const std::string &path) {
    return path;
}

struct TestScene {
    Primitive aggregate;
    std::vector<Light> lights;
    std::string description;
    float expected;
};

struct TestIntegrator {
    Integrator *integrator;
    const Film film;
    std::string description;
    TestScene scene;
};

void PrintTo(const TestIntegrator &tr, ::std::ostream *os) {
    *os << tr.description;
}

void CheckSceneAverage(const std::string &filename, float expected) {
    pstd::optional<ImageAndMetadata> im = Image::Read(filename);
    ASSERT_TRUE((bool)im);
    ASSERT_EQ(im->image.NChannels(), 3);

    float delta = .025;
    float sum = 0;

    Image &image = im->image;
    for (int t = 0; t < image.Resolution()[1]; ++t)
        for (int s = 0; s < image.Resolution()[0]; ++s)
            for (int c = 0; c < 3; ++c)
                sum += image.GetChannel(Point2i(s, t), c);
    int nPixels = image.Resolution().x * image.Resolution().y * 3;
    EXPECT_NEAR(expected, sum / nPixels, delta);
}

std::vector<TestScene> GetScenes() {
    std::vector<TestScene> scenes;

    Allocator alloc;
    static Transform identity;
    {
        // Unit sphere, Kd = 0.5, point light I = 3.1415 at center
        // -> With GI, should have radiance of 1.
        Shape sphere = new Sphere(&identity, &identity, true /* reverse orientation */, 1,
                                  -1, 1, 360);

        static ConstantSpectrum cs(0.5);
        SpectrumTexture Kd = alloc.new_object<SpectrumConstantTexture>(&cs);
        // FIXME: here and below, Materials leak...
        Material material = new DiffuseMaterial(Kd, nullptr, nullptr);

        MediumInterface mediumInterface;
        std::vector<Primitive> prims;
        prims.push_back(Primitive(
            new GeometricPrimitive(sphere, material, nullptr, mediumInterface)));
        Primitive bvh(new BVHAggregate(std::move(prims)));

        // We have to do this little dance here to make sure the spectrum is
        // properly normalized (this is usually all handled inside *Light::Create())
        ConstantSpectrum I(1);
        Float scale = Pi / SpectrumToPhotometric(&I);
        std::vector<Light> lights;
        lights.push_back(new PointLight(identity, MediumInterface(), &I, scale));

        scenes.push_back({bvh, lights, "Sphere, 1 light, Kd = 0.5", 1.0});
    }

    {
        // Unit sphere, Kd = 0.5, 4 point lights I = 3.1415/4 at center
        // -> With GI, should have radiance of 1.
        Shape sphere = new Sphere(&identity, &identity, true /* reverse orientation */, 1,
                                  -1, 1, 360);

        static ConstantSpectrum cs(0.5);
        SpectrumTexture Kd = alloc.new_object<SpectrumConstantTexture>(&cs);
        const Material material = new DiffuseMaterial(Kd, nullptr, nullptr);

        MediumInterface mediumInterface;
        std::vector<Primitive> prims;
        prims.push_back(Primitive(
            new GeometricPrimitive(sphere, material, nullptr, mediumInterface)));
        Primitive bvh(new BVHAggregate(std::move(prims)));

        // We have to do this little dance here to make sure the spectrum is
        // properly normalized (this is usually all handled inside *Light::Create())
        ConstantSpectrum I(1);
        Float scale = Pi / (4 * SpectrumToPhotometric(&I));
        std::vector<Light> lights;
        lights.push_back(new PointLight(identity, MediumInterface(), &I, scale));
        lights.push_back(new PointLight(identity, MediumInterface(), &I, scale));
        lights.push_back(new PointLight(identity, MediumInterface(), &I, scale));
        lights.push_back(new PointLight(identity, MediumInterface(), &I, scale));

        scenes.push_back({bvh, lights, "Sphere, 1 light, Kd = 0.5", 1.0});
    }

    {
        // Unit sphere, Kd = 0.5, Le = 0.5
        // -> With GI, should have radiance of 1.
        Shape sphere = new Sphere(&identity, &identity, true /* reverse orientation */, 1,
                                  -1, 1, 360);

        static ConstantSpectrum cs(0.5);
        SpectrumTexture Kd = alloc.new_object<SpectrumConstantTexture>(&cs);
        const Material material = new DiffuseMaterial(Kd, nullptr, nullptr);

        // We have to do this little dance here to make sure the spectrum is
        // properly normalized (this is usually all handled inside *Light::Create())
        ConstantSpectrum Le(1);
        Float scale = 0.5 / SpectrumToPhotometric(&Le);
        Light areaLight = new DiffuseAreaLight(identity, MediumInterface(), &Le, scale,
                                               sphere, nullptr, Image(), nullptr, false);

        std::vector<Light> lights;
        lights.push_back(areaLight);

        MediumInterface mediumInterface;
        std::vector<Primitive> prims;
        prims.push_back(Primitive(
            new GeometricPrimitive(sphere, material, lights.back(), mediumInterface)));
        Primitive bvh(new BVHAggregate(std::move(prims)));

        scenes.push_back({bvh, lights, "Sphere, Kd = 0.5, Le = 0.5", 1.0});
    }

#if 0
    {
        // Unit sphere, Kd = 0.25, Kr = .5, point light I = 7.4 at center
        // -> With GI, should have radiance of ~1.
        Shape sphere = new Sphere(
            &identity, &identity, true /* reverse orientation */, 1, -1, 1, 360);

        static ConstantSpectrum cs5(0.5), cs25(0.25);
        SpectrumTexture Kd =
            alloc.new_object<SpectrumConstantTexture>(&cs25);
        SpectrumTexture Kr =
            alloc.new_object<SpectrumConstantTexture>(&cs5);
        SpectrumTexture black =
            alloc.new_object<SpectrumConstantTexture>(Spectra::Zero());
        SpectrumTexture white =
            alloc.new_object<SpectrumConstantTexture>(Spectra::One());
        FloatTexture zero =
            alloc.new_object<FloatConstantTexture>(0.);
        FloatTexture one =
            alloc.new_object<FloatConstantTexture>(1.);
        const Material material = new UberMaterial(
            Kd, black, Kr, black, zero, zero, one, nullptr, false, nullptr);

        MediumInterface mediumInterface;
        std::vector<Primitive> prims;
        prims.push_back(Primitive(new GeometricPrimitive(
            sphere, material, nullptr, mediumInterface)));
        Primitive bvh(new BVHAggregate(std::move(prims)));

        static ConstantSpectrum I(3. * Pi);
        std::vector<Light> lights;
        lights.push_back(std::make_unique<PointLight>(identity,
                                                      nullptr, &I, Allocator()));

        scenes.push_back({bvh, lights, "Sphere, 1 light, Kd = 0.25 Kr = 0.5", 1.0});
    }
#endif

#if 0
  {
    // Unit sphere, Kd = 0.25, Kr = .5, Le .587
    // -> With GI, should have radiance of ~1.
    Shape sphere = new Sphere(
        &identity, &identity, true /* reverse orientation */, 1, -1, 1, 360);

    static ConstantSpectrum cs5(0.5), cs25(0.25);
    SpectrumTexture Kd =
        alloc.new_object<SpectrumConstantTexture>(&cs25);
    SpectrumTexture Kr =
        alloc.new_object<SpectrumConstantTexture>(&cs5);
    SpectrumTexture black =
        alloc.new_object<SpectrumConstantTexture>(Spectra::Zero());
    SpectrumTexture white =
        alloc.new_object<SpectrumConstantTexture>(Spectra::One());
    FloatTexture zero =
        alloc.new_object<FloatConstantTexture>(0.);
    FloatTexture one =
        alloc.new_object<FloatConstantTexture>(1.);
    std::shared_ptr<Material> material = std::make_shared<UberMaterial>(
        Kd, black, Kr, black, zero, zero, zero, white, one, nullptr, false, nullptr);

    static ConstantSpectrum Le(0.587);
    std::shared_ptr<AreaLight> areaLight = std::make_shared<DiffuseAreaLight>(
        identity, nullptr, &Le, 8, sphere, nullptr, true, false,
        std::make_shared<ParameterDictionary>(std::initializer_list<const NamedValues *>{}, nullptr));

    MediumInterface mediumInterface;
    std::vector<std::shared_ptr<Primitive>> prims;
    prims.push_back(Primitive(new GeometricPrimitive(
        sphere, material, areaLight, mediumInterface)));
    Primitive bvh(new BVHAggregate(std::move(prims)));

    std::vector<std::shared_ptr<Light>> lights;
    lights.push_back(std::move(areaLight));

    scenes.push_back({bvh, lights, "Sphere, Kd = 0.25 Kr = 0.5, Le = 0.587", 1.0});
  }
#endif

    return scenes;
}

std::vector<std::pair<Sampler, std::string>> GetSamplers(const Point2i &resolution) {
    static std::vector<std::pair<Sampler, std::string>> samplers;
    if (!samplers.empty())
        return samplers;

    int sqrtSpp = 16;
    if (NSpectrumSamples < 4)
        sqrtSpp *= 2;
    int spp = sqrtSpp * sqrtSpp;

    samplers.push_back(std::make_pair(new HaltonSampler(spp, resolution), "Halton"));
    samplers.push_back(
        std::make_pair(new PaddedSobolSampler(spp, RandomizeStrategy::PermuteDigits),
                       "Padded Sobolspp"));
    samplers.push_back(std::make_pair(
        new ZSobolSampler(spp, Point2i(16, 16), RandomizeStrategy::PermuteDigits),
        "Z Sobol"));
    samplers.push_back(
        std::make_pair(new SobolSampler(spp, resolution, RandomizeStrategy::None),
                       "Sobol Not Randomized"));
    samplers.push_back(std::make_pair(
        new SobolSampler(spp, resolution, RandomizeStrategy::PermuteDigits),
        "Sobol XOR Scramble"));
    samplers.push_back(
        std::make_pair(new SobolSampler(spp, resolution, RandomizeStrategy::Owen),
                       "Sobol Owen Scramble"));
    samplers.push_back(std::make_pair(new IndependentSampler(spp), "Independent"));
    samplers.push_back(
        std::make_pair(new StratifiedSampler(sqrtSpp,sqrtSpp, true), "Stratified"));
    samplers.push_back(std::make_pair(new PMJ02BNSampler(spp), "PMJ02bn"));

    return samplers;
}

std::vector<TestIntegrator> GetIntegrators() {
    std::vector<TestIntegrator> integrators;

    Point2i resolution(10, 10);
    static Transform id;
    AnimatedTransform identity(id, 0, id, 1);
    for (const auto &scene : GetScenes()) {
        // Path tracing integrators
        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            PerspectiveCamera *camera = new PerspectiveCamera(
                cbp, 45, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0., 10.);

            const Film filmp = camera->GetFilm();
            Integrator *integrator = new PathIntegrator(8, camera, sampler.first,
                                                        scene.aggregate, scene.lights);
            integrators.push_back({integrator, filmp,
                                   "Path, depth 8, Perspective, " + sampler.second +
                                       ", " + scene.description,
                                   scene});
        }

        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            OrthographicCamera *camera = new OrthographicCamera(
                cbp, Bounds2f(Point2f(-.1, -.1), Point2f(.1, .1)), 0., 10.);
            const Film filmp = camera->GetFilm();

            Integrator *integrator = new PathIntegrator(8, camera, sampler.first,
                                                        scene.aggregate, scene.lights);
            integrators.push_back(
                {integrator, filmp,
                 "Path, depth 8, Ortho, " + sampler.second + ", " + scene.description,
                 scene});
        }

        // Volume path tracing integrators
        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            PerspectiveCamera *camera = new PerspectiveCamera(
                cbp, 45, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0., 10.);
            const Film filmp = camera->GetFilm();

            Integrator *integrator = new VolPathIntegrator(8, camera, sampler.first,
                                                           scene.aggregate, scene.lights);
            integrators.push_back({integrator, filmp,
                                   "VolPath, depth 8, Perspective, " + sampler.second +
                                       ", " + scene.description,
                                   scene});
        }
        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            OrthographicCamera *camera = new OrthographicCamera(
                cbp, Bounds2f(Point2f(-.1, -.1), Point2f(.1, .1)), 0., 10.);
            const Film filmp = camera->GetFilm();

            Integrator *integrator = new VolPathIntegrator(8, camera, sampler.first,
                                                           scene.aggregate, scene.lights);
            integrators.push_back(
                {integrator, filmp,
                 "VolPath, depth 8, Ortho, " + sampler.second + ", " + scene.description,
                 scene});
        }

        // Simple path (perspective only, still sample light and BSDFs). Yolo
        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            PerspectiveCamera *camera = new PerspectiveCamera(
                cbp, 45, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0., 10.);

            const Film filmp = camera->GetFilm();
            Integrator *integrator = new SimplePathIntegrator(
                8, true, true, camera, sampler.first, scene.aggregate, scene.lights);
            integrators.push_back({integrator, filmp,
                                   "SimplePath, depth 8, Perspective, " + sampler.second +
                                       ", " + scene.description,
                                   scene});
        }

        // BDPT
        for (auto &sampler : GetSamplers(resolution)) {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            PerspectiveCamera *camera = new PerspectiveCamera(
                cbp, 45, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0., 10.);
            const Film filmp = camera->GetFilm();

            Integrator *integrator =
                new BDPTIntegrator(camera, sampler.first, scene.aggregate, scene.lights,
                                   6, false, false, false);
            integrators.push_back({integrator, filmp,
                                   "BDPT, depth 8, Perspective, " + sampler.second +
                                       ", " + scene.description,
                                   scene});
        }

        // MLT
        {
            Filter filter = new BoxFilter(Vector2f(0.5, 0.5));
            FilmBaseParameters fp(resolution, Bounds2i(Point2i(0, 0), resolution), filter,
                                  1., PixelSensor::CreateDefault(),
                                  inTestDir("test.exr"));
            RGBFilm *film = new RGBFilm(fp, RGBColorSpace::sRGB);
            CameraBaseParameters cbp(CameraTransform(identity), film, nullptr, {},
                                     nullptr);
            PerspectiveCamera *camera = new PerspectiveCamera(
                cbp, 45, Bounds2f(Point2f(-1, -1), Point2f(1, 1)), 0., 10.);
            const Film filmp = camera->GetFilm();

            Integrator *integrator =
                new MLTIntegrator(camera, scene.aggregate, scene.lights, 8 /* depth */,
                                  100000 /* n bootstrap */, 1000 /* nchains */,
                                  1024 /* mutations per pixel */, 0.01 /* sigma */,
                                  0.3 /* large step prob */, false /* regularize */);
            integrators.push_back({integrator, filmp,
                                   "MLT, depth 8, Perspective, " + scene.description,
                                   scene});
        }
    }

    return integrators;
}

struct RenderTest : public testing::TestWithParam<TestIntegrator> {};

TEST_P(RenderTest, RadianceMatches) {
    const TestIntegrator &tr = GetParam();
    tr.integrator->Render();
    CheckSceneAverage(inTestDir("test.exr"), tr.scene.expected);
    // The SpatialLightSampler class keeps a per-thread cache that
    // must be cleared out between test runs. In turn, this means that we
    // must delete the Integrator here in order to make sure that its
    // destructor runs. (This is ugly and should be fixed in a better way.)
    delete tr.integrator;

    EXPECT_EQ(0, remove(inTestDir("test.exr").c_str()));
}

INSTANTIATE_TEST_CASE_P(AnalyticTestScenes, RenderTest,
                        testing::ValuesIn(GetIntegrators()));
