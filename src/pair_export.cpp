#include <tcl.h>
#include "Sta.hh"
#include "Graph.hh"
#include "Network.hh"
#include "PathRef.hh"
#include "PathVertex.hh"
#include "MinMax.hh"
#include <chrono>
#include <fstream>
#include <unordered_map>
#include <deque>
#include <cmath>
#include <iomanip>
using namespace sta;
using namespace std;
namespace nativepairs {
double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
struct Score {
 double peak=0,sum=0,sq=0,soft=0;
 void add(const Score& w){peak=max(peak,w.peak);sum+=w.sum;sq+=w.sq;soft+=w.soft;}
};
struct Item {PathRef p;int pred=-1,left=0;Score a;string net;Item(const Path* q):p(q){}};
string clean(string s){s.erase(remove(s.begin(),s.end(),'\\'),s.end());return s;}
static int go(ClientData,Tcl_Interp* interp,int argc,const char** argv){
 string c=argv[1];
 Sta* st=Sta::sta();auto nw=st->network();auto mm=MinMax::max();
 double w=-st->worstSlack(mm);double t0=now();
 unordered_map<string,string> root;
 ifstream in(c+".map");string k,l;while(in>>k>>l)root[k]=l;
 double t1=now();
 deque<Item> nodes;unordered_map<uint64_t,int> ids;
 auto intern=[&](const Path* p){
  uint64_t key=(uint64_t(p->vertexId(st))<<32)|uint32_t(p->tagIndex(st));
  auto r=ids.emplace(key,nodes.size());if(r.second)nodes.emplace_back(p);return r.first->second;
 };
 vector<pair<string,double>> eps;
 for(auto v:*st->endpoints()){
  VertexPathIterator it(v,st);double bad=0;PathRef winner;
  while(it.hasNext()){auto p=it.next();if(p->minMax(st)!=mm||p->isClock(st))continue;
    double a=-p->slack(st);if(a>bad){bad=a;winner=PathRef(p);}
  }
  if(bad>0){
   double x=bad/w;nodes[intern(&winner)].a.add({x,x,x*x,x*exp(6*(x-1))});
   eps.emplace_back(nw->pathName(v->pin()),bad*1e9);
  }
 }
 double t2=now();
 for(size_t i=0;i<nodes.size();i++){
  auto& u=nodes[i];PathRef p;u.p.prevPath(st,p);
  if(p.isNull()||p.isClock(st))continue;
  u.pred=intern(&p);nodes[u.pred].left++;
  auto sink=u.p.pin(st);auto drv=p.pin(st);
  if(nw->isDriver(drv)&&!nw->isDriver(sink)){
   auto n=nw->net(sink);if(!n)n=nw->net(drv);
   if(n)u.net=clean(nw->pathName(n));
  }
 }
 double t3=now();
 vector<int> q;for(int i=0;i<int(nodes.size());i++)if(!nodes[i].left)q.push_back(i);
 unordered_map<string,Score> post,orig;int unmapped=0;
 unordered_map<string,double> pairs;
 for(size_t i=0;i<q.size();i++){
  auto& u=nodes[q[i]];
  if(!u.net.empty()){
   auto r=root.find(u.net); if(r==root.end())return TCL_ERROR;
   auto key=r->second+"\t"+clean(nw->pathName(u.p.pin(st)));
   pairs[key]=max(pairs[key],u.a.peak);
  }
  if(u.pred>=0){auto& v=nodes[u.pred];v.a.add(u.a);if(--v.left==0)q.push_back(u.pred);}
 }

 ofstream out(c+".sink");out<<setprecision(12);
 for(auto& [k,x]:pairs)out<<k<<'\t'<<x<<'\n';
 out.close();
 printf("PAIRS %zu %.6f\n",pairs.size(),now()-t0);
 return out.good()&&q.size()==nodes.size()?TCL_OK:TCL_ERROR;
}
}
extern "C" int Pairs_Init(Tcl_Interp* i){Tcl_CreateCommand(i,"pairs",nativepairs::go,nullptr,nullptr);return TCL_OK;}
